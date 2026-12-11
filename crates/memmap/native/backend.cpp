#define NOMINMAX
#include <windows.h>
#include <d3d11.h>
#include <d3d12.h>
#include <avrt.h>
#include <d3dcompiler.h>
#include <dxgi.h>
#include <wrl/client.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <intrin.h>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;
using Clock = std::chrono::steady_clock;
using Word = uint32_t;
constexpr UINT pageBytes = 65536, words = pageBytes / 4;
static std::string lastError;
static void check(HRESULT result, const char* operation) {
    if (FAILED(result)) {
        char msg[160];
        snprintf(msg, sizeof msg, "%s failed (HRESULT 0x%08lx)", operation, (unsigned long)result);
        throw std::runtime_error(msg);
    }
}
struct Sample {
    double elapsedMs, metadataMs, submitMs;
    uint64_t uploaded, downloaded, runs;
    double payloadWaitMs, cpuLandMs, rearmMs;
    uint64_t queueDmaCalls;
    uint64_t queuePayloadBytes;
};
struct VirtualFreePages {
    void operator()(Word* p) const { if (p) VirtualFree(p, 0, MEM_RELEASE); }
};
struct Span { UINT lo, hi; }; // Byte offsets, exclusive end
using Transfer = int(*)(void*, int, const Span*, UINT, UINT);
// Copy consecutive source byte ranges into a packed host-visible metadata buffer.
using ReadMetadata = const Word*(*)(void*, UINT, const Span*, UINT);
using PublishWriter = int(*)(void*,UINT,UINT,UINT,UINT,int);
struct Dispatch { UINT mode, count, stride, width, seed; };
// Stress stores touch one independently offset dword in each 4 KiB block.
static UINT writerOffset(UINT seed, UINT page, UINT i, bool stress) {
    UINT first=(seed*67)&(words-1);
    if(!stress) return (first+i)&(words-1);
    if(seed&0x20000000u) {
        UINT hash=(page*0x9e3779b9u)^(i*0x85ebca6bu)^seed;
        return ((((first>>4)+i)&1023)<<4) | (i ? (hash^(hash>>16))&15 : first&15);
    }
    if (!(seed&0x40000000u) || !i) return (first+i)&(words-1);
    UINT hash=(page*0x9e3779b9u)^(i*0x85ebca6bu)^seed;
    return ((((first>>10)+i)&15)<<10) | ((hash^(hash>>16))&1023);
}
#include "resident_queue.h"

class Bench {
    bool noStaging;
    bool stressWrites;
    ReadMetadata readMetadata=nullptr;
    PublishWriter publishWriter=nullptr;
    std::vector<Span> metadataRanges;
    Transfer transfer = nullptr;
    bool inlineSmallUploads=false, stageSmallReadbacks=false;
    void* transferContext = nullptr;
    UINT cpuEdits = 8;
    std::vector<Span> uploads;
    struct Edits { Dispatch gpu; UINT cpuCount; };
    std::vector<Edits> group, replay;
    bool deferOracle = false;
    UINT pages, bytes, logicalPages, leafWords;
    std::unique_ptr<Word, VirtualFreePages> cpu;
    std::unique_ptr<ResidentQueue> residentQueue;
    std::filesystem::path queueShader;
    bool queueActive=false, profileQueue=false;
    std::vector<UINT> storedWords;
    std::vector<void*> written;
    std::vector<Word> reference, bitmap, earlySnapshot;
    UINT earlyOffset = 0;
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> ctx;
    ComPtr<ID3D11Buffer> data, snapshot, mask, readData, readMask, params;
    ComPtr<ID3D11UnorderedAccessView> dataView, hashView;
    ComPtr<ID3D11ShaderResourceView> snapshotView, dataRaw;
    std::array<ComPtr<ID3D11ComputeShader>, 6> writers;
    std::array<ComPtr<ID3D11UnorderedAccessView>, 12> markViews;
    ComPtr<ID3D11ComputeShader> compare, hashBefore, hashAfter;
    ComPtr<ID3D11Query> finished;
    std::vector<Word> summary;
    std::optional<Dispatch> pending;
    Sample sample{};
    Clock::time_point start;
    Clock::time_point metaStart;

    ComPtr<ID3D11Buffer> buffer(UINT size, UINT bind, UINT misc, UINT element,
                                bool staging = false, const void* initial = nullptr) {
        D3D11_BUFFER_DESC desc{};
        if (staging && noStaging) throw std::runtime_error("D3D staging allocation in direct mode");
        desc.ByteWidth = size;
        desc.BindFlags = bind;
        desc.MiscFlags = misc;
        desc.StructureByteStride = element;
        desc.Usage = staging ? D3D11_USAGE_STAGING : D3D11_USAGE_DEFAULT;
        desc.CPUAccessFlags = staging ? D3D11_CPU_ACCESS_READ : 0;
        D3D11_SUBRESOURCE_DATA init{initial, 0, 0};
        ComPtr<ID3D11Buffer> b;
        check(device->CreateBuffer(&desc, initial ? &init : nullptr, &b), "CreateBuffer");
        return b;
    }
    ComPtr<ID3D11ComputeShader> shader(const wchar_t* path, const char* entry, int mode) {
        D3D_SHADER_MACRO defs[] = {{"STRESS_WRITES", stressWrites ? "1" : "0"},
                                   {"PER_STORE", mode == 1 ? "1" : "0"},
                                   {"PER_GROUP", mode == 2 ? "1" : "0"},
                                   {"COMPARE_HASH", mode == 10 ? "1" : "0"},
                                   {"FLAT", mode == 3 ? "1" : "0"},
                                   {"FINE", mode == 4 ? "1" : "0"}, {"HIER", mode == 5 ? "1" : "0"},
                                   {nullptr, nullptr}};
        ComPtr<ID3DBlob> code, error;
        HRESULT hr = D3DCompileFromFile(path, defs, nullptr, entry, "cs_5_0",
                                        D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &error);
        if (FAILED(hr) && error) throw std::runtime_error((const char*)error->GetBufferPointer());
        check(hr, "D3DCompileFromFile");
        ComPtr<ID3D11ComputeShader> result;
        check(device->CreateComputeShader(code->GetBufferPointer(),code->GetBufferSize(),
                                          nullptr,&result),"CreateComputeShader");
        return result;
    }
    const uint8_t* map(ID3D11Buffer* b) {
        if (noStaging) throw std::runtime_error("D3D staging map in direct mode");
        D3D11_MAPPED_SUBRESOURCE m{};
        check(ctx->Map(b, 0, D3D11_MAP_READ, 0, &m), "Map readback");
        return static_cast<const uint8_t*>(m.pData);
    }
    static D3D11_BOX box(Span s) { return {s.lo, 0, 0, s.hi, 1, 1}; }
    UINT markWords(UINT mode) const {
        if (mode == 8) return leafWords;
        if (mode == 9) return pages*16/32;
        if (mode == 11) return leafWords + (leafWords+31)/32;
        return pages/32;
    }
    void fetchWords(UINT from, UINT count, UINT to) {
        auto region = box({from*4,(from+count)*4});
        if (noStaging) {
            if (to*4 != sample.downloaded) throw std::runtime_error("Non-packed metadata request");
            metadataRanges.push_back({from*4,(from+count)*4});
        } else ctx->CopySubresourceRegion(readMask.Get(),0,to*4,0,0,mask.Get(),0,&region);
        sample.downloaded += uint64_t(count)*4;
    }

public:
    void configure(Transfer fn, ReadMetadata metadata, PublishWriter writer, void* context, UINT edits, bool defer, UINT routes) {
        if (pending || !group.empty() || edits > bytes/4096) throw std::runtime_error("Invalid mirror configuration");
        if (noStaging && (routes&2)) throw std::runtime_error("Staged readback in direct mode");
        bool useQueue=(routes&4)!=0;
        if (useQueue && !queueActive) {
            if(!residentQueue) residentQueue=std::make_unique<ResidentQueue>(device.Get(),cpu.get(),bytes,queueShader,stressWrites);
            residentQueue->syncWhole(false);
            if (ResetWriteWatch(cpu.get(),bytes)) throw std::runtime_error("reset after D3D12 import");
        } else if (!useQueue && queueActive) {
            if (ResetWriteWatch(cpu.get(),bytes)) throw std::runtime_error("resume CPU write-watch");
            // Transfer fixture ownership between variants after the checked CPU fence.
            ctx->UpdateSubresource(data.Get(),0,nullptr,cpu.get(),0,0);
            ctx->End(finished.Get()); ctx->Flush(); waitForWriter();
        }
        queueActive=useQueue;
        profileQueue=(routes&8)!=0;
        publishWriter=writer;
        transfer=fn; readMetadata=metadata; transferContext=context; cpuEdits=edits; deferOracle=defer;
        inlineSmallUploads=(routes&1)!=0; stageSmallReadbacks=(routes&2)!=0;
    }
    void sharedPointers(void** handle, void** host) {
        ComPtr<IDXGIResource> resource;
        check(data.As(&resource),"shared DXGI buffer");
        check(resource->GetSharedHandle(handle),"GetSharedHandle");
        // Complete initialization before the first HIP upload.
        ctx->End(finished.Get()); ctx->Flush(); waitForWriter();
        *host=cpu.get();
    }
    void sharedMask(void** handle,UINT* size) {
        ComPtr<IDXGIResource> resource;
        check(mask.As(&resource),"shared mask resource");
        check(resource->GetSharedHandle(handle),"shared mask handle");
        D3D11_BUFFER_DESC desc{}; mask->GetDesc(&desc); *size=desc.ByteWidth;
    }
    void waitForWriter() {
        HRESULT status;
        while ((status=ctx->GetData(finished.Get(),nullptr,0,D3D11_ASYNC_GETDATA_DONOTFLUSH))==S_FALSE)
            SwitchToThread();
        check(status,"D3D writer completion");
    }
    void verifyBatch(bool checkDevice=false) {
        if (checkDevice && noStaging) throw std::runtime_error("Direct verification requires HIP readback");
        for (const auto& e:replay) applyOracle(e);
        replay.clear();
        if (!earlySnapshot.empty()) {
            if (!std::equal(earlySnapshot.begin(),earlySnapshot.end(),reference.begin()+earlyOffset))
                throw std::runtime_error("First fenced tile differs from oracle");
            earlySnapshot.clear();
        }
        if (memcmp(cpu.get(),reference.data(),bytes)) throw std::runtime_error("CPU mirror mismatch");
        if (queueActive) {
            residentQueue->syncWhole(true);
            if(memcmp(cpu.get(),reference.data(),bytes)) throw std::runtime_error("D3D12 GPU mirror mismatch");
        }
        if (checkDevice) {
            ctx->CopyResource(readData.Get(),data.Get());
            bool equal=memcmp(map(readData.Get()),reference.data(),bytes)==0;
            ctx->Unmap(readData.Get(),0);
            if (!equal) throw std::runtime_error("GPU mirror mismatch");
        }
    }
    // The CPU landing profiler reads a freshly transferred packed fragment.
    const uint8_t* mapPacked(UINT size) {
        if (!size || size > bytes) throw std::runtime_error("Packed fragment outside source");
        auto region = box({0, size});
        ctx->CopySubresourceRegion(readData.Get(),0,0,0,0,data.Get(),0,&region);
        return map(readData.Get());
    }
    void unmapPacked() { ctx->Unmap(readData.Get(),0); }
    const Word* initialWords() const { return reference.data(); }
    std::string adapter;
    uint64_t luid = 0;
    uint64_t dedicatedBytes = 0;
    Bench(UINT pageCount, UINT logical, const wchar_t* path, bool scale, bool shared,bool direct,bool stress) : noStaging(direct), stressWrites(stress), pages(pageCount), bytes(pages * pageBytes),
        logicalPages(logical), leafWords((logical+31)/32),
        written(bytes / 4096), reference(bytes / 4), bitmap(pages / 32) {
        queueShader=std::filesystem::path(path).parent_path()/L"queue.hlsl";
        ComPtr<IDXGIFactory1> factory;
        check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "CreateDXGIFactory1");
        for (UINT i = 0;; ++i) {
            ComPtr<IDXGIAdapter1> a;
            auto hr = factory->EnumAdapters1(i, &a);
            if (hr == DXGI_ERROR_NOT_FOUND) throw std::runtime_error("No hardware AMD adapter");
            check(hr, "EnumAdapters1");
            DXGI_ADAPTER_DESC1 desc{};
            check(a->GetDesc1(&desc), "GetDesc1");
            if (desc.VendorId != 0x1002 || (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) continue;
            D3D_FEATURE_LEVEL level = D3D_FEATURE_LEVEL_11_0;
            check(D3D11CreateDevice(a.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, &level, 1,
                                    D3D11_SDK_VERSION, &device, nullptr, &ctx), "D3D11CreateDevice");
            char name[512]{};
            if (!WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, name, sizeof name,
                                     nullptr, nullptr)) throw std::runtime_error("Adapter name conversion failed");
            adapter = name;
            memcpy(&luid,&desc.AdapterLuid,sizeof(luid));
            dedicatedBytes = desc.DedicatedVideoMemory;
            if (uint64_t(logicalPages)*pageBytes > dedicatedBytes)
                throw std::runtime_error("Requested logical coverage exceeds dedicated VRAM");
            break;
        }
        cpu.reset(static_cast<Word*>(VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT |
                                                  MEM_WRITE_WATCH, PAGE_READWRITE)));
        if (!cpu) throw std::runtime_error("VirtualAlloc write-watch failed");
        // Identical high-entropy starting contents avoid measuring special treatment of zero pages.
        Word state = 0xb10c123u;
        for (auto& word : reference) {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            word = state;
        }
        memcpy(cpu.get(), reference.data(), bytes);
        if (ResetWriteWatch(cpu.get(), bytes)) throw std::runtime_error("ResetWriteWatch failed");
        data = buffer(bytes, D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_SHADER_RESOURCE,
                      D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS | (shared ? D3D11_RESOURCE_MISC_SHARED : 0), 0, false, reference.data());
        snapshot = buffer(bytes, D3D11_BIND_SHADER_RESOURCE, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, 4);
        const UINT maskBytes = scale ? 4*std::max({markWords(9),markWords(11),pages}) : pages/8;
        mask = buffer(maskBytes, D3D11_BIND_UNORDERED_ACCESS, D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS |
                      (direct ? D3D11_RESOURCE_MISC_SHARED : 0), 0);
        if (!direct) {
            readData = buffer(bytes, 0, 0, 0, true);
            readMask = buffer(maskBytes, 0, 0, 0, true);
        }
        params = buffer(32, D3D11_BIND_CONSTANT_BUFFER, 0, 0);
        D3D11_UNORDERED_ACCESS_VIEW_DESC desc{};
        desc.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
        desc.Format = DXGI_FORMAT_R32_UINT;
        desc.Buffer.NumElements = bytes/4;
        check(device->CreateUnorderedAccessView(data.Get(),&desc,&dataView), "data UAV");
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
        desc.Buffer.Flags = D3D11_BUFFER_UAV_FLAG_RAW;
        for (UINT i=0;i<(scale?12u:6u);++i) {
            if (i==6 || i==7) continue; // Reserved historical mode IDs.
            desc.Buffer.NumElements = markWords(i);
            check(device->CreateUnorderedAccessView(mask.Get(), &desc, &markViews[i]), "mask UAV");
        }
        auto hashes = buffer(pages*8, D3D11_BIND_UNORDERED_ACCESS, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, 8);
        check(device->CreateUnorderedAccessView(hashes.Get(), nullptr, &hashView), "hash UAV");
        check(device->CreateShaderResourceView(snapshot.Get(), nullptr, &snapshotView), "snapshot SRV");
        for (int i = 0; i < (scale?6:3); ++i) writers[i] = shader(path, "writer", i);
        compare = shader(path, "diff", 0);
        hashBefore = shader(path, "hashPage", 0);
        hashAfter = shader(path, "hashPage", 10);
        if (scale) {
            D3D11_QUERY_DESC eventDesc{D3D11_QUERY_EVENT,0};
            check(device->CreateQuery(&eventDesc,&finished),"completion query");

        }
    }

    // Model a producer reporting one bulk write through its normal API. The
    // buffer is circular, so a frame may contain two page-aligned spans.
    static void referenceBulk(Word *dst, UINT seed, UINT first, UINT count) {
        UINT value = seed * 2654435761u + first;
        for (UINT i = 0; i < count; ++i)
            dst[i] = value++ * 0x85ebca6bu;
    }
    // Both the mirror address and the produced length are multiples of 4 KiB.
    // Finish the streaming stores before publishing the tile to the GPU.
    static void fillBulk(Word *dst, UINT seed, UINT first, UINT count) {
        constexpr UINT step = 0x85ebca6bu;
        const UINT base = (seed * 2654435761u + first) * step;
        auto values = _mm_setr_epi32(base, base + step, base + 2u * step, base + 3u * step);
        const auto increment = _mm_set1_epi32(4u * step);
        for (UINT i = 0; i < count; i += 4) {
            _mm_stream_si128(reinterpret_cast<__m128i *>(dst + i), values);
            values = _mm_add_epi32(values, increment);
        }
        _mm_sfence();
    }
    template <class Fill>
    void writeBulk(Word *dst, UINT seed, UINT blocks, Fill fill, std::vector<Span> *spans = nullptr) const {
        UINT pos = (seed & (pages - 1)) * words;
        UINT remaining = blocks * 1024;
        while (remaining) {
            UINT count = std::min(remaining, bytes / 4 - pos);
            if (spans)
                spans->push_back({4 * pos, 4 * (pos + count)});
            fill(dst + pos, seed, blocks * 1024 - remaining, count);
            remaining -= count;
            pos = 0;
        }
    }

    void uploadEdits(UINT seed) {
        // CPU edits include a word consumed by the first GPU writer.
        uploads.clear();
        storedWords.clear();
        bool bulk = stressWrites && (seed & 0x02000000u);
        if (bulk) {
            writeBulk(cpu.get(), seed, cpuEdits, fillBulk, queueActive ? &uploads : nullptr);
            if (queueActive) {
                sample.uploaded = uint64_t(cpuEdits) * 4096;
                return;
            }
        } else {
            for (UINT j = 0; j < cpuEdits; ++j) {
                UINT at = cpuWord(seed, j, cpuEdits);
                cpu.get()[at] ^= seed | 1u;
                if (queueActive)
                    storedWords.push_back(at);
            }
        }
        if (queueActive) {
            std::sort(storedWords.begin(), storedWords.end());
            storedWords.erase(std::unique(storedWords.begin(), storedWords.end()), storedWords.end());
            residentQueue->packStores(storedWords, cpu.get());
            sample.uploaded = storedWords.size() * 8;
            return;
        }
        ULONG_PTR n = written.size();
        ULONG granule = 0;
        if (GetWriteWatch(WRITE_WATCH_FLAG_RESET, cpu.get(), bytes, written.data(), &n, &granule))
            throw std::runtime_error("GetWriteWatch failed");
        UINT expected=stressWrites && (seed&0x04000000u) ? 256 : cpuEdits;
        if (n != expected || (n && granule != 4096))
            throw std::runtime_error("Unexpected CPU dirty set: got "+std::to_string(n)+
                " pages at "+std::to_string(granule)+" bytes, expected "+std::to_string(expected));
        const bool directUpload=transfer && !(inlineSmallUploads && n<16);
        for (ULONG_PTR j = 0; j < n; ++j) {
            auto offset = UINT(static_cast<uint8_t*>(written[j]) - reinterpret_cast<uint8_t*>(cpu.get()));
            auto region = box({offset, offset + granule});
            if (directUpload) uploads.push_back({offset,offset+granule});
            else ctx->UpdateSubresource(data.Get(), 0, &region, written[j], 0, 0);
            sample.uploaded += granule;
        }
        if (directUpload && n && !transfer(transferContext,1,uploads.data(),UINT(uploads.size()),granule))
            throw std::runtime_error("HIP upload failed");
    }

    void submit(Dispatch command,bool final=true) {
        if (pending) throw std::runtime_error("Collect the pending submission first");
        const auto [mode,count,stride,width,seed]=command;
        if (mode >= markViews.size() || !markViews[mode] || !count || count > pages || !(stride & 1) || !width || width > words)
            throw std::runtime_error("Invalid workload");
        const bool first=group.empty();
        if (((!first || !final || noStaging) && mode!=9) ||
            (!first && group.front().gpu.mode!=mode)) throw std::runtime_error("Invalid grouped detector");
        if (noStaging && (!transfer || !readMetadata)) throw std::runtime_error("Missing direct transport");
        const bool usesMask=mode!=0 && mode!=4 && mode!=10;
        // The benchmark's bulk API produces consecutive immutable tiles. Its
        // dense writer starts at the same address and reads only its own words.
        const UINT bulkBytes = cpuEdits * 4096;
        const bool streamBulk = first && final && queueActive && stressWrites && (seed & 0x02000000u) &&
                                stride == 1 && width == words && count * pageBytes <= bulkBytes;
        if (first) {
            sample = {};
            metadataRanges.clear();
            start = Clock::now();
            if (streamBulk)
                sample.uploaded = bulkBytes;
            else
                uploadEdits(seed);
        }
        group.push_back({command, first ? cpuEdits : 0});
        if (publishWriter || queueActive) {
            if (mode != 9 || !noStaging)
                throw std::runtime_error("Invalid producer mirror mode");
            if (queueActive) {
                if (streamBulk)
                    residentQueue->submitBulk(command, bulkBytes, profileQueue, [seed](Word *dst, UINT first, UINT n) {
                        fillBulk(dst, seed, first, n);
                    });
                else residentQueue->submit(command, uploads, first, final, profileQueue, UINT(storedWords.size()));
            } else if (!publishWriter(transferContext, count, stride, width, seed, first))
                throw std::runtime_error("HIP mirror writer failed");
            if (final) {
                if (!queueActive) for (const auto& e:group) sample.downloaded+=uint64_t(e.gpu.count)*4;
                pending=command;
                sample.submitMs=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
            }
            return;
        }
        UINT inputs[] = {seed, pages-1, stride, width, logicalPages/4,pages/4,leafWords,0};
        ctx->UpdateSubresource(params.Get(), 0, nullptr, inputs, 0, 0);
        ctx->CSSetConstantBuffers(0, 1, params.GetAddressOf());
        if (mode == 1) ctx->CopyResource(snapshot.Get(), data.Get());
        const UINT zeros[4]{};
        if (first && usesMask) ctx->ClearUnorderedAccessViewUint(markViews[mode].Get(), zeros);
        ID3D11UnorderedAccessView* uavs[] = {dataView.Get(), markViews[mode].Get(), hashView.Get()};
        ctx->CSSetUnorderedAccessViews(0, 3, uavs, nullptr);
        if (mode == 5) {
            ctx->CSSetShader(hashBefore.Get(), nullptr, 0);
            ctx->Dispatch(pages, 1, 1);
        }
        constexpr UINT writerForMode[] = {0,0,1,2,0,0,0,0,3,4,0,5};
        ctx->CSSetShader(writers[writerForMode[mode]].Get(), nullptr, 0);
        ctx->Dispatch(count, 1, 1);
        if (mode == 1) {
            ctx->CSSetShaderResources(0, 1, snapshotView.GetAddressOf());
            ctx->CSSetShader(compare.Get(), nullptr, 0);
            ctx->Dispatch(pages, 1, 1);
            ID3D11ShaderResourceView* empty = nullptr;
            ctx->CSSetShaderResources(0, 1, &empty);
        }
        if (mode == 5) {
            ctx->CSSetShader(hashAfter.Get(), nullptr, 0);
            ctx->Dispatch(pages, 1, 1);
        }
        ID3D11UnorderedAccessView* empty[3]{};
        ctx->CSSetUnorderedAccessViews(0, 3, empty, nullptr);
        if (!final) {ctx->Flush();return;}
        if (mode==11) fetchWords(leafWords,(leafWords+31)/32,0);
        else if (mode==10) ctx->End(finished.Get());
        else if (usesMask) fetchWords(0,markWords(mode),0);
        else ctx->CopyResource(readData.Get(), data.Get());
        if (noStaging) ctx->End(finished.Get());
        ctx->Flush();
        pending = command;
        sample.submitMs = std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    }

    const Word* dirtyMask(UINT& wordCount) {
        if (!pending) throw std::runtime_error("No pending submission");
        metaStart = Clock::now();
        const auto mode = pending->mode;
        wordCount = mode==9 ? pages/2 : pages/32;
        if (queueActive) {
            residentQueue->wait();
            sample.queuePayloadBytes = residentQueue->publishedBytes();
            wordCount = 0;
            return cpu.get(); // Valid empty span for the common collector.
        }
        bitmap.assign(wordCount,0);
        const Word* src;
        if (noStaging) {
            if (!publishWriter) waitForWriter();
            src=readMetadata(transferContext,mode,metadataRanges.data(),UINT(metadataRanges.size()));
            if (!src) throw std::runtime_error("HIP metadata read failed");
        } else src=reinterpret_cast<const Word*>(map(readMask.Get()));
        if (mode==8 || mode==11) {
            auto decode = [&](UINT w,Word bits) {
                if (!bits) return;
                const UINT islandWords=logicalPages/128, residentWords=pages/128;
                if (w%islandWords >= residentWords) throw std::runtime_error("Dirty bit in unmapped region");
                bitmap[(w/islandWords)*residentWords + w%islandWords] = bits;
            };
            if (mode==8) for (UINT w=0;w<leafWords;++w) decode(w,src[w]);
            else {
                const UINT n=(leafWords+31)/32;
                summary.assign(src,src+n);
                ctx->Unmap(readMask.Get(),0);
                std::vector<Span> leaves;
                for (UINT w=0;w<n;++w) {
                    Word bits=summary[w];
                    while (bits) {
                        unsigned long bit;
                        _BitScanForward(&bit,bits);
                        UINT leaf=w*32+bit;
                        if (!leaves.empty() && leaves.back().hi==leaf) ++leaves.back().hi;
                        else leaves.push_back({leaf,leaf+1});
                        bits &= bits-1;
                    }
                }
                for (auto s:leaves) fetchWords(s.lo,s.hi-s.lo,s.lo);
                src=reinterpret_cast<const Word*>(map(readMask.Get()));
                for (auto s:leaves) for (UINT w=s.lo;w<s.hi;++w) decode(w,src[w]);
            }
        } else memcpy(bitmap.data(),src,wordCount*4);
        if (!noStaging) ctx->Unmap(readMask.Get(),0);
        return bitmap.data();
    }

    Sample collect(const Span* spans, UINT rangeCount, UINT copyBytes) {
        if (!pending) throw std::runtime_error("No pending submission");
        const auto [mode, count, stride, width, seed] = *pending;
        const bool usesMask = mode != 0 && mode != 4 && mode != 10;
        const auto metadataBytes=sample.downloaded;
        if (usesMask) sample.metadataMs = std::chrono::duration<double,std::milli>(Clock::now()-metaStart).count();
        if (rangeCount > bytes/4096 || copyBytes<4096 || copyBytes>bytes || (copyBytes & (copyBytes-1)))
            throw std::runtime_error("Bad copy geometry");
        auto host = reinterpret_cast<uint8_t*>(cpu.get());
        const auto payloadStart = Clock::now();
        bool directReadback=transfer!=nullptr;
        if (directReadback && stageSmallReadbacks && rangeCount<16) {
            uint64_t total=0;
            for(UINT i=0;i<rangeCount;++i) total+=spans[i].hi-spans[i].lo;
            if(total<=256*1024) directReadback=false;
        }
        for (UINT r = 0; r < rangeCount; ++r) {
            Span s = spans[r];
            if (s.lo >= s.hi || s.hi > bytes || s.lo % copyBytes || s.hi % copyBytes ||
                (r && spans[r-1].hi > s.lo)) throw std::runtime_error("Bad readback span");
            auto region = box(s);
            if (usesMask && !directReadback)
                ctx->CopySubresourceRegion(readData.Get(), 0, s.lo, 0, 0, data.Get(), 0, &region);
            sample.downloaded += s.hi-s.lo;
        }
        if (directReadback) {
            if (!transfer(transferContext,0,spans,rangeCount,copyBytes)) throw std::runtime_error("HIP readback failed");
            sample.payloadWaitMs = std::chrono::duration<double,std::milli>(Clock::now()-payloadStart).count();
        } else if (rangeCount) {
            auto source = map(readData.Get());
            const auto mapped = Clock::now();
            sample.payloadWaitMs = std::chrono::duration<double,std::milli>(mapped-payloadStart).count();
            for (UINT r = 0; r < rangeCount; ++r) {
                Span s = spans[r];
                if (mode) memcpy(host+s.lo, source+s.lo, s.hi-s.lo);
                else {
                    for (UINT offset = s.lo; offset < s.hi; offset += pageBytes)
                        if (memcmp(host+offset, source+offset, pageBytes))
                            memcpy(host+offset, source+offset, pageBytes);
                }
            }
            ctx->Unmap(readData.Get(), 0);
            sample.cpuLandMs = std::chrono::duration<double,std::milli>(Clock::now()-mapped).count();
        }
        // The host landing is already present on the device. Retire those write-watch marks.
        if (mode==10) {
            HRESULT done;
            while ((done=ctx->GetData(finished.Get(),nullptr,0,0))==S_FALSE) SwitchToThread();
            check(done,"GPU completion");
        }
        const auto rearm = Clock::now();
        if (!queueActive && ResetWriteWatch(cpu.get(), bytes)) throw std::runtime_error("ResetWriteWatch failed");
        sample.rearmMs = std::chrono::duration<double,std::milli>(Clock::now()-rearm).count();
        sample.runs = rangeCount;
        sample.elapsedMs = std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        if (mode==10) {
            // Restore the shared test fixture for the next strategy, outside measured work.
            ctx->CopyResource(readData.Get(),data.Get());
            memcpy(host,map(readData.Get()),bytes);
            ctx->Unmap(readData.Get(),0);
            if (ResetWriteWatch(cpu.get(),bytes)) throw std::runtime_error("ResetWriteWatch failed");
        }
        if (usesMask && !queueActive) {
            std::vector<bool> expectedRegions(bytes/copyBytes);
            const UINT unit=mode==9?4096:pageBytes;
            std::vector<Word> expectedMask(bitmap.size(),0);
            for (const auto& edits:group) {
                const auto& d=edits.gpu;
                const UINT first=(d.seed*67)&(words-1);
                for (UINT g=0;g<d.count;++g) {
                    const UINT base=((d.seed+g*d.stride)&(pages-1))*pageBytes;
                    auto expect=[&](UINT lo,UINT hi) {
                        if (hi<=lo) return;
                        for (UINT p=(base+lo*4)/unit;p<=(base+hi*4-1)/unit;++p)
                            expectedMask[p/32]|=1u<<(p%32);
                        for (UINT r=(base+lo*4)/copyBytes;r<=(base+hi*4-1)/copyBytes;++r)
                            expectedRegions[r]=true;
                    };
                    if(stressWrites && (d.seed&0x20000000u)) {
                        // One word per cache line covers all 16 subpages.
                        expect(0,words);
                    } else if(stressWrites && (d.seed&0x40000000u)) {
                        for(UINT i=0;i<d.width;++i) {
                            UINT at=writerOffset(d.seed,base/pageBytes,i,true);
                            expect(at,at+1);
                        }
                    } else {
                        expect(first,std::min(words,first+d.width));
                        if(first+d.width>words) expect(0,first+d.width-words);
                    }
                }
            }
            if (bitmap!=expectedMask) throw std::runtime_error("Unexpected GPU dirty bitmap");
            const auto regions = std::count(expectedRegions.begin(), expectedRegions.end(), true);
            if (sample.downloaded != uint64_t(regions)*copyBytes + metadataBytes)
                throw std::runtime_error("Readback bytes differ from expected region coverage");
        }
        if (publishWriter || queueActive) {
            sample.downloaded=metadataBytes;
            if(queueActive) sample.downloaded+=sample.queuePayloadBytes;
            else for (const auto& e:group) sample.downloaded+=uint64_t(e.gpu.count)*e.gpu.width*4;
        }
        replay.insert(replay.end(),group.begin(),group.end());
        group.clear();
        if (!deferOracle) verifyBatch();
        pending.reset();
        return sample;
    }
private:
    UINT cpuWord(UINT seed,UINT j,UINT total) const {
        if(stressWrites && (seed&0x04000000u)) {
            UINT page=(seed+(j/8)%256*7919)&(bytes/4096-1);
            return page*1024+((seed+17*(j%8))&1023);
        }
        if(total<=pages) return ((seed+113*j)&(pages-1))*words+((seed*67)&(words-1));
        // An odd multiplier scatters edits onto distinct OS pages. Edit zero
        // aliases the first word read by the GPU producer.
        UINT first=((seed&(pages-1))*words+((seed*67)&(words-1)));
        return (((first/1024+j*7919)&(bytes/4096-1))*1024)+(first&1023);
    }
public:
    Span waitFirstTile(bool capture) {
        Span tile=residentQueue->waitFirstTile();
        if (capture && tile.hi > tile.lo) {
            earlyOffset=tile.lo/4;
            earlySnapshot.assign(cpu.get()+earlyOffset,cpu.get()+tile.hi/4);
        }
        return tile;
    }
    void profile(double* out) const { residentQueue->lastProfile(out); }
private:
    void applyOracle(const Edits& e) {
        const auto [mode,count,stride,width,seed]=e.gpu;
        if(stressWrites && (seed&0x02000000u))
            writeBulk(reference.data(),seed,e.cpuCount,referenceBulk);
        else for (UINT j=0;j<e.cpuCount;++j)
            reference[cpuWord(seed,j,e.cpuCount)] ^= seed|1u;
        for (UINT g=0;g<count;++g) {
            const UINT base=((seed+g*stride)&(pages-1))*words;
            for (UINT i=0;i<width;++i) {
                const UINT at=base+writerOffset(seed,base/words,i,stressWrites);
                UINT key=seed*17+at*3;
                if(stressWrites && (seed&0x08000000u) && (!(seed&0x10000000u) || (at&1024u))) {
                    key^=key>>16; key*=0x7feb352du; key^=key>>15; key*=0x846ca68bu; key^=key>>16;
                }
                if (!(stressWrites && (seed & 0x80000000u) && (!(seed & 0x10000000u) || !(at & 1024u))))
                    reference[at]^=key|1u;
            }
        }
    }
};

static std::unique_ptr<Bench> bench;
extern "C" int dp_wait_first_tile(Span* tile, int capture) {
    try { *tile = bench->waitFirstTile(capture != 0); return 1; }
    catch (const std::exception& e) {lastError=e.what(); return 0;}
}
extern "C" void dp_queue_profile(double* out) { bench->profile(out); }
// Apply Windows' multimedia scheduling to the thread releasing frame work.
// RAII in the Rust caller scopes the registration to the timed suite.
extern "C" HANDLE dp_frame_thread_begin() {
    DWORD task=0;
    return AvSetMmThreadCharacteristicsW(L"Games",&task);
}
extern "C" void dp_frame_thread_end(HANDLE registration) {
    if (registration) AvRevertMmThreadCharacteristics(registration);
}
// One pacing timer per benchmark thread. All reference paths share it.
extern "C" void dp_frame_sleep(UINT micros) {
    struct PacingTimer {
        HANDLE timer=CreateWaitableTimerExW(nullptr,nullptr,CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,TIMER_ALL_ACCESS);
        ~PacingTimer() { if (timer) CloseHandle(timer); }
    };
    static thread_local PacingTimer pacing;
    LARGE_INTEGER due{};
    due.QuadPart=-10LL*micros;
    if (pacing.timer && SetWaitableTimer(pacing.timer,&due,0,nullptr,nullptr,FALSE)) {
        WaitForSingleObject(pacing.timer,INFINITE);
    } else {
        Sleep(micros/1000);
    }
}
extern "C" const uint8_t* dp_staging_map(UINT size) {
    try { return bench->mapPacked(size); }
    catch (const std::exception& e) { lastError = e.what(); return nullptr; }
}
extern "C" void dp_staging_unmap() { bench->unmapPacked(); }
extern "C" const Word* dp_initial_words() { return bench->initialWords(); }
extern "C" __declspec(dllexport) const char* dp_open(UINT pages, uint64_t logicalBytes, int scale, const wchar_t* path) {
    try {
        if (pages < 128 || pages > 2048 || (pages & (pages-1)) || logicalBytes<uint64_t(pages)*pageBytes ||
            logicalBytes/pageBytes > UINT32_MAX || logicalBytes%(8ull<<20)) throw std::runtime_error("Invalid geometry");
        bench = std::make_unique<Bench>(pages,UINT(logicalBytes/pageBytes),path,scale!=0,scale>=2,scale>=3,scale==4);
        return bench->adapter.c_str();
    } catch (const std::exception& e) { lastError = e.what(); return nullptr; }
}
extern "C" __declspec(dllexport) int dp_submit(UINT mode, UINT count, UINT stride, UINT width, UINT seed) {
    try { bench->submit({mode,count,stride,width,seed}); return 1; }
    catch (const std::exception& e) { lastError = e.what(); return 0; }
}
extern "C" __declspec(dllexport) const Word* dp_dirty_mask(UINT* count) {
    try { return bench->dirtyMask(*count); }
    catch (const std::exception& e) { lastError = e.what(); return nullptr; }
}
extern "C" int dp_submit_group(UINT mode,UINT count,UINT stride,UINT width,UINT seed,int final) {
    try {bench->submit({mode,count,stride,width,seed},final!=0);return 1;}
    catch(const std::exception& e){lastError=e.what();return 0;}
}
extern "C" int dp_collect_mirror(const Span* ranges, UINT count, UINT copyBytes, Sample* sample) {
    try { *sample = bench->collect(ranges, count, copyBytes); return 1; }
    catch (const std::exception& e) { lastError = e.what(); return 0; }
}
// Existing clients of the optional DLL allocate the original timing record.
static_assert(offsetof(Sample,queueDmaCalls)==72,"preserve DLL timing record");
extern "C" __declspec(dllexport) int dp_collect(const Span* ranges, UINT count, UINT copyBytes, void* result) {
    Sample sample{};
    if (!dp_collect_mirror(ranges,count,copyBytes,&sample)) return 0;
    memcpy(result,&sample,offsetof(Sample,queueDmaCalls));
    return 1;
}
extern "C" __declspec(dllexport) const char* dp_error() { return lastError.c_str(); }
extern "C" __declspec(dllexport) uint64_t dp_dedicated_bytes() { return bench->dedicatedBytes; }
extern "C" __declspec(dllexport) void dp_close() { bench.reset(); }
extern "C" int dp_shared_pointers(void** handle,void** host,uint64_t* luid) {
    try { bench->sharedPointers(handle,host); *luid=bench->luid; return 1; }
    catch(const std::exception& e){ lastError=e.what(); return 0; }
}
extern "C" int dp_shared_mask(void** handle,UINT* size) {
    try {bench->sharedMask(handle,size);return 1;}
    catch(const std::exception& e){lastError=e.what();return 0;}
}
extern "C" int dp_configure_transfer(Transfer fn,ReadMetadata metadata,PublishWriter writer,void* context,UINT edits,int defer,UINT routes) {
    try { bench->configure(fn,metadata,writer,context,edits,defer!=0,routes); return 1; }
    catch(const std::exception& e){ lastError=e.what(); return 0; }
}
extern "C" int dp_verify_batch(int verifyViaD3D) {
    try { bench->verifyBatch(verifyViaD3D!=0); return 1; }
    catch(const std::exception& e){ lastError=e.what(); return 0; }
}
