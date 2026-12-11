#[path = "../build_support/shader_sources.rs"]
mod shader_sources;

#[test]
fn missing_replacement_sources_are_an_error() {
    let root = std::env::temp_dir().join(format!(
        "delphinium-build-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock after Unix epoch")
            .as_nanos()
    ));
    std::fs::create_dir_all(&root).expect("temporary test directory");
    let missing = root.join("missing-replacement-sources");
    let error = shader_sources::source_files(&missing).unwrap_err();
    let _ = std::fs::remove_dir_all(&root);
    assert!(error.contains("cannot read replacement shader sources"));
    assert!(error.contains(&*missing.to_string_lossy()));
}

#[test]
fn an_error_while_listing_is_an_error() {
    let sources = std::path::Path::new("shaders/replace");
    let entries = vec![
        Ok(sources.join("0123456789abcdef.compute.views")),
        Err(std::io::Error::other("injected read error")),
        Ok(sources.join("fedcba9876543210.pixel.hlsl")),
    ];
    let error = shader_sources::collect_paths(sources, entries.into_iter()).unwrap_err();
    assert!(error.contains("cannot enumerate replacement shader sources"));
    assert!(error.contains("injected read error"));
}

#[test]
fn a_full_listing_keeps_every_path() {
    let sources = std::path::Path::new("shaders/replace");
    let paths = vec![
        sources.join("0123456789abcdef.compute.views"),
        sources.join("fedcba9876543210.pixel.hlsl"),
    ];
    let listed = shader_sources::collect_paths(sources, paths.clone().into_iter().map(Ok)).unwrap();
    assert_eq!(listed, paths);
}

#[test]
fn a_source_is_compiled_under_its_key_and_stage() {
    let name = shader_sources::output_name;
    assert_eq!(name("postfx.CS_DepthUpscale.53bf43a0abccda0e.compute"), "53bf43a0abccda0e.compute");
    assert_eq!(name("PS_CompositeNMB.6318f669e4f17d65.pixel"), "6318f669e4f17d65.pixel");
    assert_eq!(name("6318f669e4f17d65.pixel"), "6318f669e4f17d65.pixel");
    assert_eq!(name("pixel"), "pixel");
}

#[test]
fn a_source_with_the_heap_layout_inside_an_include_gets_every_heap_size() {
    // The build makes the heap-2097152 container for exactly the sources this finds.
    use std::path::Path;
    let read = |p: &Path| match p.to_str()?.replace('\\', "/").as_str() {
        "replace/filter.hlsli" => Some("#include \"common.hlsli\"\n".to_string()),
        "replace/common.hlsli" => Some("#include \"view_heap_layout.hlsli\"\n".to_string()),
        "replace/plain.hlsli" => Some("float f() { return 0; }\n".to_string()),
        _ => None,
    };
    let has = |source: &str| shader_sources::includes_heap_layout(source, Path::new("replace"), &read);
    assert!(has("#include \"../replace/view_heap_layout.hlsli\"\n"));
    assert!(has("  #include \"../replace/view_heap_layout.hlsli\"  \n"));
    assert!(has("#include \"filter.hlsli\"\n"));
    assert!(has("#include \"plain.hlsli\"\n#include \"common.hlsli\"\n"));
    assert!(!has("#include \"plain.hlsli\"\n"));
    assert!(!has("// #include \"../replace/view_heap_layout.hlsli\"\n"));
    assert!(!has("float4 main() : SV_Target0 { return 0; }\n"));
}

#[test]
fn an_output_whose_source_has_gone_is_removed_with_its_variants() {
    let out = std::env::temp_dir().join(format!("delphinium-prune-test-{}", std::process::id()));
    let heap = out.join("heap-2097152");
    std::fs::create_dir_all(&heap).expect("temporary test directory");
    let files = ["0123456789abcdef.compute.dxil", "0123456789abcdef.compute.user", "fedcba9876543210.pixel.dxil", "fedcba9876543210.pixel.user"];
    for f in files {
        std::fs::write(out.join(f), "").unwrap();
        std::fs::write(heap.join(f), "").unwrap();
    }
    shader_sources::prune(&out, &["0123456789abcdef.compute"]);
    let left = |dir: &std::path::Path| {
        let mut n: Vec<String> = std::fs::read_dir(dir).unwrap().flatten().filter(|e| e.path().is_file()).map(|e| e.file_name().into_string().unwrap()).collect();
        n.sort();
        n
    };
    let (top, inner) = (left(&out), left(&heap));
    let _ = std::fs::remove_dir_all(&out);
    assert_eq!(top, ["0123456789abcdef.compute.dxil", "0123456789abcdef.compute.user"]);
    assert_eq!(inner, top);
}
