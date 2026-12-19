fn main() {
    println!("cargo:rerun-if-env-changed=LIBLLAMA_DIR");
    if std::env::var_os("CARGO_FEATURE_LLAMA_FFI").is_some() {
        if let Ok(dir) = std::env::var("LIBLLAMA_DIR") {
            println!("cargo:rustc-link-search=native={dir}");
        }
        println!("cargo:rustc-link-lib=dylib=llama");
    }
}
