// A single Direct3D 12 queue owns the VRAM mirror and the write-watched host
// allocation during this variant. The caller fences before returning CPU ownership.
class ResidentQueue {
    static constexpr auto uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    UINT size;
    bool stressWrites;
    UINT64 firstTileFence = 0;
    Span firstTile{};
    uint64_t sequence = 0;
    ComPtr<ID3D12Device3> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    ComPtr<ID3D12QueryHeap> timestamps;
    UINT burstCount = 0, timestampOffset = 0;
    static constexpr UINT tileBytes = 8u << 20;
    UINT bulkChunks = 0, exchangeChunks = 0;
    UINT64 frequency = 0;
    struct Event {
        HANDLE handle = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        ~Event() {
            if (handle)
                CloseHandle(handle);
        }
    } event;
    std::unique_ptr<Word, VirtualFreePages> log;
    ComPtr<ID3D12Heap> hostHeap, logHeap;
    ComPtr<ID3D12Resource> local, host, records, counter;
    ComPtr<ID3D12RootSignature> signature;
    ComPtr<ID3D12PipelineState> writer, packetUpload;
    Word *cpuMirror;
    D3D12_RESOURCE_DESC desc(UINT n) {
        return {D3D12_RESOURCE_DIMENSION_BUFFER,
                0,
                n,
                1,
                1,
                1,
                DXGI_FORMAT_UNKNOWN,
                {1, 0},
                D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS};
    }
    void wrap(void *ptr, UINT n, ComPtr<ID3D12Heap> &heap, ComPtr<ID3D12Resource> &resource) {
        check(device->OpenExistingHeapFromAddress(ptr, IID_PPV_ARGS(&heap)), "open CPU allocation");
        auto shape = desc(n);
        shape.Flags |= D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER;
        check(device->CreatePlacedResource(heap.Get(), 0, &shape, uav, nullptr, IID_PPV_ARGS(&resource)),
              "alias CPU allocation");
    }
    void transition(ID3D12Resource *r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to) {
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition = {r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, from, to};
        list->ResourceBarrier(1, &b);
    }
    void orderWrites() {
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        list->ResourceBarrier(1, &b);
    }
    void open(bool first) {
        if (first)
            check(allocator->Reset(), "reset command allocator");
        check(list->Reset(allocator.Get(), nullptr), "reset command list");
        list->SetComputeRootSignature(signature.Get());
        list->SetComputeRootUnorderedAccessView(0, local->GetGPUVirtualAddress());
        list->SetComputeRootUnorderedAccessView(1, host->GetGPUVirtualAddress());
        list->SetComputeRootUnorderedAccessView(2, records->GetGPUVirtualAddress());
        list->SetComputeRootUnorderedAccessView(4, counter->GetGPUVirtualAddress());
    }
    void issue(bool final) {
        check(list->Close(), "close command list");
        ID3D12CommandList *lists[] = {list.Get()};
        queue->ExecuteCommandLists(1, lists);
        if (final)
            check(queue->Signal(fence.Get(), ++sequence), "signal CPU consumer");
    }
    void denseCopy(bool toHost, UINT offset, UINT n) {
        auto *src = toHost ? local.Get() : host.Get();
        auto *dst = toHost ? host.Get() : local.Get();
        transition(src, uav, D3D12_RESOURCE_STATE_COPY_SOURCE);
        transition(dst, uav, D3D12_RESOURCE_STATE_COPY_DEST);
        UINT first = std::min(n, size - offset);
        list->CopyBufferRegion(dst, offset, src, offset, first);
        if (first < n)
            list->CopyBufferRegion(dst, 0, src, 0, n - first);
        transition(src, D3D12_RESOURCE_STATE_COPY_SOURCE, uav);
        transition(dst, D3D12_RESOURCE_STATE_COPY_DEST, uav);
    }
    void compile(const std::filesystem::path &path, const char *entry,
                 ComPtr<ID3D12PipelineState> &pipeline) {
        ComPtr<ID3DBlob> code, errors;
        D3D_SHADER_MACRO defines[] = {{"STRESS_WRITES", stressWrites ? "1" : "0"}, {nullptr, nullptr}};
        auto hr = D3DCompileFromFile(path.c_str(), defines, nullptr, entry, "cs_5_1",
                                     D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &errors);
        if (FAILED(hr) && errors)
            throw std::runtime_error(static_cast<char *>(errors->GetBufferPointer()));
        check(hr, "compile mirror writer");
        D3D12_COMPUTE_PIPELINE_STATE_DESC state{};
        state.pRootSignature = signature.Get();
        state.CS = {code->GetBufferPointer(), code->GetBufferSize()};
        check(device->CreateComputePipelineState(&state, IID_PPV_ARGS(&pipeline)), "create mirror pipeline");
    }

  public:
    ResidentQueue(ID3D11Device *d11, Word *cpu, UINT n, const std::filesystem::path &path, bool stress)
        : size(n), stressWrites(stress), cpuMirror(cpu) {
        ComPtr<IDXGIDevice> dxgi;
        check(d11->QueryInterface(IID_PPV_ARGS(&dxgi)), "find adapter for mirror queue");
        ComPtr<IDXGIAdapter> adapter;
        check(dxgi->GetAdapter(&adapter), "get mirror adapter");
        check(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)),
              "create mirror device");
        D3D12_COMMAND_QUEUE_DESC q{};
        check(device->CreateCommandQueue(&q, IID_PPV_ARGS(&queue)), "create mirror queue");
        check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "create mirror fence");
        if (!event.handle)
            throw std::runtime_error("create mirror event");
        check(device->CreateCommandAllocator(q.Type, IID_PPV_ARGS(&allocator)), "create command allocator");
        check(device->CreateCommandList(0, q.Type, allocator.Get(), nullptr, IID_PPV_ARGS(&list)),
              "create command list");
        check(list->Close(), "initialize command list");
        D3D12_HEAP_PROPERTIES heap{D3D12_HEAP_TYPE_DEFAULT};
        heap.CreationNodeMask = heap.VisibleNodeMask = 1;
        auto shape = desc(n);
        check(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &shape, uav, nullptr,
                                              IID_PPV_ARGS(&local)),
              "allocate local mirror");
        auto counterShape = desc(4);
        check(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &counterShape, uav, nullptr,
                                              IID_PPV_ARGS(&counter)), "allocate page count");
        timestampOffset = 65536 + (size / 4096) * 8;
        // A wrap and a boundary between exchange and upload can split a tile.
        UINT queryCount = std::max(16u, 2 * ((size + tileBytes - 1) / tileBytes + 2));
        UINT logBytes = (timestampOffset + queryCount * sizeof(UINT64) + 65535) & ~65535u;
        log.reset(
            static_cast<Word *>(VirtualAlloc(nullptr, logBytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)));
        if (!log)
            throw std::runtime_error("allocate producer record buffer");
        wrap(cpu, n, hostHeap, host);
        wrap(log.get(), logBytes, logHeap, records);
        D3D12_QUERY_HEAP_DESC queries{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, queryCount};
        check(device->CreateQueryHeap(&queries, IID_PPV_ARGS(&timestamps)), "create GPU timestamps");
        check(queue->GetTimestampFrequency(&frequency), "read GPU timestamp frequency");
        D3D12_ROOT_PARAMETER params[5]{};
        for (UINT i = 0; i < 3; ++i) {
            params[i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
            params[i].Descriptor.ShaderRegister = i;
        }
        params[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[3].Constants = {0, 0, 8};
        params[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        params[4].Descriptor.ShaderRegister = 3;
        D3D12_ROOT_SIGNATURE_DESC root{5, params};
        ComPtr<ID3DBlob> blob;
        check(D3D12SerializeRootSignature(&root, D3D_ROOT_SIGNATURE_VERSION_1, &blob, nullptr),
              "serialize mirror signature");
        check(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                          IID_PPV_ARGS(&signature)),
              "create mirror signature");
        compile(path, "writeMirror", writer);
        compile(path, "uploadPackets", packetUpload);
    }
    void waitFor(UINT64 value) {
        if (fence->GetCompletedValue() < value) {
            check(fence->SetEventOnCompletion(value, event.handle), "schedule consumer event");
            if (WaitForSingleObject(event.handle, 30000) != WAIT_OBJECT_0)
                throw std::runtime_error("mirror GPU timeout");
        }
        check(device->GetDeviceRemovedReason(), "mirror device status");
    }
    void wait() { waitFor(sequence); }
    ~ResidentQueue() {
        if (SUCCEEDED(queue->Signal(fence.Get(), ++sequence)))
            if (SUCCEEDED(fence->SetEventOnCompletion(sequence, event.handle)))
                WaitForSingleObject(event.handle, 30000);
    }
    void syncWhole(bool toHost) {
        open(true);
        denseCopy(toHost, 0, size);
        issue(true);
        wait();
    }
    void lastProfile(double *out) const {
        auto samples =
            reinterpret_cast<const UINT64 *>(reinterpret_cast<const uint8_t *>(log.get()) + timestampOffset);
        auto ms = [&](UINT64 ticks) { return double(ticks) * 1000. / frequency; };
        if (bulkChunks) {
            std::fill_n(out, 5, 0.);
            for (UINT i = 0; i < bulkChunks; ++i)
                out[i < exchangeChunks ? 1 : 0] += ms(samples[2 * i + 1] - samples[2 * i]);
            out[3] = out[0] + out[1];
            out[4] = out[0];
            return;
        }
        const UINT k = (burstCount - 1) * 4;
        for (UINT j = 0; j < 3; ++j)
            out[j] = ms(samples[k + j + 1] - samples[k + j]);
        out[3] = 0;
        for (UINT b = 0; b < burstCount; ++b)
            out[3] += ms(samples[4 * b + 3] - samples[4 * b]);
        out[4] = ms(samples[1] - samples[0]);
    }
    void packStores(const std::vector<UINT> &offsets, const Word *cpu) {
        if (offsets.size() > size / 4096)
            throw std::runtime_error("CPU packet capacity exceeded");
        auto *packets = log.get() + 65536 / 4;
        for (size_t i = 0; i < offsets.size(); ++i) {
            packets[2 * i] = offsets[i] * 4;
            packets[2 * i + 1] = cpu[offsets[i]];
        }
    }
    // log[0] stays zero. log[1] receives one aggregate for benchmark traffic
    // accounting. Neither the host nor the copy scheduler reads page IDs.
    void copyCount(bool reset) {
        auto *src = reset ? records.Get() : counter.Get();
        auto *dst = reset ? counter.Get() : records.Get();
        transition(src, uav, D3D12_RESOURCE_STATE_COPY_SOURCE);
        transition(dst, uav, D3D12_RESOURCE_STATE_COPY_DEST);
        list->CopyBufferRegion(dst, reset ? 0 : 4, src, 0, 4);
        transition(src, D3D12_RESOURCE_STATE_COPY_SOURCE, uav);
        transition(dst, D3D12_RESOURCE_STATE_COPY_DEST, uav);
    }
    uint64_t publishedBytes() const { return uint64_t(log.get()[1]) * 4096; }
    Span waitFirstTile() {
        if (firstTileFence) waitFor(firstTileFence);
        return firstTile;
    }
    void resolve(UINT count) {
        transition(records.Get(), uav, D3D12_RESOURCE_STATE_COPY_DEST);
        list->ResolveQueryData(timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, count, records.Get(), timestampOffset);
        transition(records.Get(), D3D12_RESOURCE_STATE_COPY_DEST, uav);
    }
    // Explicit CPU bulk writes release immutable, disjoint tiles.
    template <class Fill> void submitBulk(const Dispatch &d, UINT uploadBytes, bool profile, Fill fill) {
        const UINT output = d.count * pageBytes;
        const UINT start = (d.seed & (size / pageBytes - 1)) * pageBytes;
        firstTileFence = 0;
        firstTile = {};
        bulkChunks = exchangeChunks = 0;
        for (UINT done = 0; done < uploadBytes;) {
            UINT offset = (start + done) & (size - 1);
            UINT n = std::min({tileBytes, size - offset, uploadBytes - done});
            const bool returning = done < output;
            if (returning) n = std::min(n, output - done);
            fill(cpuMirror + offset / 4, done / 4, n / 4);
            open(done == 0);
            if (!done) copyCount(true);
            if (profile) list->EndQuery(timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2 * bulkChunks);
            if (returning) {
                UINT constants[] = {size/pageBytes-1, 1, words, d.seed, offset/pageBytes, 0, 1, 0};
                list->SetComputeRoot32BitConstants(3, 8, constants, 0);
                list->SetPipelineState(writer.Get());
                list->Dispatch(n / 4096, 1, 1);
                orderWrites();
                ++exchangeChunks;
            } else denseCopy(false, offset, n);
            if (profile) list->EndQuery(timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2 * bulkChunks + 1);
            ++bulkChunks;
            done += n;
            if (done == uploadBytes) {
                copyCount(false);
                if (profile) resolve(2 * bulkChunks);
            }
            issue(done == uploadBytes);
        }
    }
    void submit(const Dispatch &d, const std::vector<Span> &edits, bool first, bool final, bool profile,
                   UINT packetCount) {
        if (first) {
            bulkChunks = burstCount = 0;
            firstTileFence = 0;
            firstTile = {};
        }
        if (burstCount >= 4) throw std::runtime_error("too many frame bursts");
        open(first);
        auto stamp = [&](UINT position) {
            if (profile) list->EndQuery(timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 4*burstCount + position);
        };
        stamp(0);
        if (first) copyCount(true);
        const UINT pageMask = size/pageBytes - 1;
        const bool whole = d.count == pageMask + 1;
        // In the synthetic writer each region depends only on itself, so a full
        // odd-stride permutation can be submitted in contiguous physical order.
        const UINT stride = whole ? 1 : d.stride;
        UINT constants[] = {pageMask, stride, d.width, d.seed, whole ? 0 : d.seed & pageMask, packetCount, 0, 0};
        list->SetComputeRoot32BitConstants(3, 8, constants, 0);
        if (first && packetCount) {
            list->SetPipelineState(packetUpload.Get());
            list->Dispatch((packetCount + 255) / 256, 1, 1);
            orderWrites();
        } else if (first) {
            for (auto span : edits) denseCopy(false, span.lo, span.hi - span.lo);
        }
        stamp(1);
        // A single-release contiguous writer can hand off its first tile
        // independently. Subsequent groups never read or rewrite those pages.
        UINT prefix = std::min({tileBytes/pageBytes, pageMask + 1 - constants[4], d.count});
        if (first && final && stride == 1 && prefix < d.count) {
            list->SetPipelineState(writer.Get());
            list->Dispatch(prefix * 16, 1, 1);
            orderWrites();
            issue(true);
            firstTileFence = sequence;
            firstTile = {constants[4]*pageBytes,(constants[4]+prefix)*pageBytes};
            open(false);
            constants[4] = (constants[4]+prefix) & pageMask;
            list->SetComputeRoot32BitConstants(3, 8, constants, 0);
        } else prefix = 0;
        list->SetPipelineState(writer.Get());
        list->Dispatch((d.count-prefix)*16, 1, 1);
        orderWrites();
        stamp(2);
        if (final) copyCount(false);
        stamp(3);
        ++burstCount;
        if (profile && final) resolve(4*burstCount);
        issue(final);
    }
};
