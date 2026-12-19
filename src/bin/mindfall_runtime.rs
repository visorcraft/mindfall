use std::path::PathBuf;
use std::process;
use std::sync::Arc;

use mindfall::protocol::{ProtocolContext, ProtocolExecutor};
use mindfall::runtime::{
    HashEmbeddingProvider, MindfallRuntime, RuntimeConfig, ScriptedLlamaBackend, TriPiBackend,
    TriPiConfig, TriPiMode,
};
use mindfall::store::MindfallStore;

fn print_usage() {
    println!("mindfall_runtime {}", env!("CARGO_PKG_VERSION"));
    println!("Unified native Rust runtime linking mongreldb-core + optional llama.cpp FFI.");
    println!();
    println!("USAGE:");
    println!("  mindfall_runtime --db <PATH> [OPTIONS]");
    println!();
    println!("OPTIONS:");
    println!("  --db <PATH>         Path to Mindfall MongrelDB store (created if absent)");
    println!(
        "  --dim <N>           Embedding dimension for local HashEmbeddingProvider (default: 64)"
    );
    println!("  --tenant <ID>       Tenant ID (default: 1)");
    println!("  --repo <ID>         Default repository ID (default: 1)");
    println!("  --now-ns <TS>       Logical clock timestamp in nanoseconds (default: 1000)");
    println!(
        "  --exec-span <XML>   Execute a single Approach 1 control span and print <mem_result>"
    );
    println!("  --scripted <TEXT>   Run mid-stream interception loop with ScriptedLlamaBackend");
    println!("  --prompt <TEXT>     Initial prompt text (default: \"Mindfall session\")");
    println!("  --model <GGUF>        GGUF model path (for llama-ffi or --tripi-cli)");
    println!("  --draft-model <GGUF>  Optional speculative draft GGUF (alias: --drafter)");
    println!("  --drafter <GGUF>      Optional TriPi DSpark/DFlash drafter GGUF/dir");
    println!("  --drafter-k <N>       TriPi speculative draft block length (default: 3)");
    println!("  --mmproj <GGUF>       Optional multimodal projector GGUF (vision/audio)");
    println!("  --image <PATH>        Optional image input path (requires --mmproj)");
    println!("  --tripi-cli <PATH>    Drive TriPi via tripi-cli binary");
    println!("  --tripi-server <H:P>  Drive TriPi via tripi-server HTTP/1.1 (e.g. 127.0.0.1:8000)");
    println!(
        "  --profile <NAME>      Optional TriPi profile label (e.g. nemotron-bolt-e4b-accel-spec)"
    );
    println!("  --n-ctx <N>           Context window size for llama-ffi (default: 4096)");
    println!("  --n-gpu-layers <N>  GPU offload layers for llama-ffi (default: 0)");
    println!("  -V, --version       Print version");
    println!("  -h, --help          Print help");
}

struct CliArgs {
    db: Option<PathBuf>,
    dim: u32,
    tenant_id: i64,
    repo_id: i64,
    now_ns: i64,
    exec_span: Option<String>,
    scripted: Option<String>,
    prompt: String,
    model: Option<PathBuf>,
    draft_model: Option<PathBuf>,
    drafter_k: Option<u32>,
    mmproj: Option<PathBuf>,
    image: Option<PathBuf>,
    tripi_cli: Option<PathBuf>,
    tripi_server: Option<String>,
    profile: Option<String>,
    n_ctx: u32,
    n_gpu_layers: i32,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut args = std::env::args().skip(1);
    let mut cli = CliArgs {
        db: None,
        dim: 64,
        tenant_id: 1,
        repo_id: 1,
        now_ns: 1_000,
        exec_span: None,
        scripted: None,
        prompt: "Mindfall session".into(),
        model: None,
        draft_model: None,
        drafter_k: None,
        mmproj: None,
        image: None,
        tripi_cli: None,
        tripi_server: None,
        profile: None,
        n_ctx: 4096,
        n_gpu_layers: 0,
    };

    while let Some(flag) = args.next() {
        match flag.as_str() {
            "-h" | "--help" => {
                print_usage();
                process::exit(0);
            }
            "-V" | "--version" => {
                println!("mindfall_runtime {}", env!("CARGO_PKG_VERSION"));
                process::exit(0);
            }
            "--db" => {
                let v = args.next().ok_or("--db requires a path")?;
                cli.db = Some(PathBuf::from(v));
            }
            "--dim" => {
                let v = args.next().ok_or("--dim requires an integer")?;
                cli.dim = v.parse().map_err(|_| format!("invalid --dim '{v}'"))?;
            }
            "--tenant" => {
                let v = args.next().ok_or("--tenant requires an integer")?;
                cli.tenant_id = v.parse().map_err(|_| format!("invalid --tenant '{v}'"))?;
            }
            "--repo" => {
                let v = args.next().ok_or("--repo requires an integer")?;
                cli.repo_id = v.parse().map_err(|_| format!("invalid --repo '{v}'"))?;
            }
            "--now-ns" => {
                let v = args.next().ok_or("--now-ns requires an integer")?;
                cli.now_ns = v.parse().map_err(|_| format!("invalid --now-ns '{v}'"))?;
            }
            "--exec-span" => {
                cli.exec_span = Some(args.next().ok_or("--exec-span requires an XML span")?);
            }
            "--scripted" => {
                cli.scripted = Some(args.next().ok_or("--scripted requires text")?);
            }
            "--prompt" => {
                cli.prompt = args.next().ok_or("--prompt requires text")?;
            }
            "--model" => {
                let v = args.next().ok_or("--model requires a GGUF path")?;
                cli.model = Some(PathBuf::from(v));
            }
            "--draft-model" | "--drafter" => {
                let v = args.next().ok_or("--drafter requires a GGUF/dir path")?;
                cli.draft_model = Some(PathBuf::from(v));
            }
            "--drafter-k" => {
                let v = args.next().ok_or("--drafter-k requires an integer")?;
                cli.drafter_k = Some(
                    v.parse()
                        .map_err(|_| format!("invalid --drafter-k '{v}'"))?,
                );
            }
            "--mmproj" => {
                let v = args.next().ok_or("--mmproj requires a GGUF path")?;
                cli.mmproj = Some(PathBuf::from(v));
            }
            "--image" => {
                let v = args.next().ok_or("--image requires a file path")?;
                cli.image = Some(PathBuf::from(v));
            }
            "--tripi-cli" => {
                let v = args.next().ok_or("--tripi-cli requires a binary path")?;
                cli.tripi_cli = Some(PathBuf::from(v));
            }
            "--tripi-server" => {
                let v = args.next().ok_or("--tripi-server requires host:port")?;
                cli.tripi_server = Some(v);
            }
            "--profile" => {
                let v = args.next().ok_or("--profile requires a profile name")?;
                cli.profile = Some(v);
            }
            "--n-ctx" => {
                let v = args.next().ok_or("--n-ctx requires an integer")?;
                cli.n_ctx = v.parse().map_err(|_| format!("invalid --n-ctx '{v}'"))?;
            }
            "--n-gpu-layers" => {
                let v = args.next().ok_or("--n-gpu-layers requires an integer")?;
                cli.n_gpu_layers = v
                    .parse()
                    .map_err(|_| format!("invalid --n-gpu-layers '{v}'"))?;
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
    }

    Ok(cli)
}

fn open_or_create_store(path: &PathBuf, dim: u32) -> mindfall::Result<MindfallStore> {
    if path.join("_meta").exists() {
        MindfallStore::open(path)
    } else {
        MindfallStore::create(path, dim)
    }
}

fn main() {
    let cli = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            print_usage();
            process::exit(2);
        }
    };

    let Some(db_path) = cli.db else {
        eprintln!("error: --db <PATH> is required");
        print_usage();
        process::exit(2);
    };

    let store = match open_or_create_store(&db_path, cli.dim) {
        Ok(s) => Arc::new(s),
        Err(e) => {
            eprintln!("failed to open/create MindfallStore: {e}");
            process::exit(1);
        }
    };
    let embedder = Arc::new(HashEmbeddingProvider::new(cli.dim));

    if let Some(span) = cli.exec_span {
        let ctx = ProtocolContext {
            tenant_id: cli.tenant_id,
            default_repo_id: cli.repo_id,
            now_ns: cli.now_ns,
            ..Default::default()
        };
        let exec = ProtocolExecutor::new(&store, Some(embedder), ctx);
        match exec.execute_span(&span) {
            Ok(outcome) => {
                println!("{}", outcome.to_xml());
                return;
            }
            Err(e) => {
                eprintln!("protocol execution error: {e}");
                process::exit(1);
            }
        }
    }

    let cfg = RuntimeConfig {
        tenant_id: cli.tenant_id,
        default_repo_id: cli.repo_id,
        now_ns: cli.now_ns,
        ..Default::default()
    };

    if let Some(script) = cli.scripted {
        let backend = ScriptedLlamaBackend::from_script(&script);
        let mut rt = MindfallRuntime::new(store, backend, Some(embedder), cfg);
        match rt.run_turn(&cli.prompt) {
            Ok(out) => {
                println!("{}", out.full_transcript);
                eprintln!(
                    "[mindfall_runtime] events={} tokens_generated={} kv_ingested={} kv_pos={}",
                    out.events.len(),
                    out.tokens_generated,
                    out.kv_tokens_ingested,
                    out.final_kv_position
                );
                return;
            }
            Err(e) => {
                eprintln!("runtime error: {e}");
                process::exit(1);
            }
        }
    }

    if let Some(addr) = cli.tripi_server {
        let (host, port_str) = addr.rsplit_once(':').unwrap_or((addr.as_str(), "8000"));
        let port: u16 = match port_str.parse() {
            Ok(p) => p,
            Err(_) => {
                eprintln!("error: invalid --tripi-server port '{port_str}'");
                process::exit(2);
            }
        };
        let model_name = cli
            .model
            .as_ref()
            .and_then(|p| p.file_name())
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "nemotron-bolt-e4b".into());
        let backend = TriPiBackend::new(TriPiConfig {
            mode: TriPiMode::Server {
                host: host.to_string(),
                port,
                model_name,
            },
            drafter_path: cli.draft_model,
            drafter_k: cli.drafter_k.or(Some(3)),
            mmproj_path: cli.mmproj,
            image_path: cli.image,
            profile: cli.profile,
            max_tokens_per_step: 512,
            extra_cli_args: Vec::new(),
        });
        let mut rt = MindfallRuntime::new(store, backend, Some(embedder), cfg);
        match rt.run_turn(&cli.prompt) {
            Ok(out) => {
                println!("{}", out.full_transcript);
                return;
            }
            Err(e) => {
                eprintln!("tripi-server runtime error: {e}");
                process::exit(1);
            }
        }
    }

    if let Some(tripi_bin) = cli.tripi_cli {
        let Some(model_path) = cli.model else {
            eprintln!("error: --tripi-cli requires --model <GGUF>");
            process::exit(2);
        };
        let drafter_k = cli
            .drafter_k
            .or_else(|| cli.draft_model.as_ref().map(|_| 3));
        let backend = TriPiBackend::new(TriPiConfig {
            mode: TriPiMode::Cli {
                binary: tripi_bin,
                model_path,
            },
            drafter_path: cli.draft_model,
            drafter_k,
            mmproj_path: cli.mmproj,
            image_path: cli.image,
            profile: cli.profile,
            max_tokens_per_step: 512,
            extra_cli_args: Vec::new(),
        });
        let mut rt = MindfallRuntime::new(store, backend, Some(embedder), cfg);
        match rt.run_turn(&cli.prompt) {
            Ok(out) => {
                println!("{}", out.full_transcript);
                return;
            }
            Err(e) => {
                eprintln!("tripi-cli runtime error: {e}");
                process::exit(1);
            }
        }
    }

    if let Some(model_path) = cli.model {
        #[cfg(feature = "llama-ffi")]
        {
            let backend = match mindfall::runtime::llama_ffi::LlamaCppBackend::load_with_options(
                mindfall::runtime::llama_ffi::LlamaLoadOptions {
                    model_path,
                    draft_model_path: cli.draft_model,
                    mmproj_path: cli.mmproj,
                    n_ctx: cli.n_ctx,
                    n_gpu_layers: cli.n_gpu_layers,
                },
            ) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("failed to load llama.cpp model: {e}");
                    process::exit(1);
                }
            };
            let mut rt = MindfallRuntime::new(store, backend, Some(embedder), cfg);
            match rt.run_turn(&cli.prompt) {
                Ok(out) => {
                    println!("{}", out.full_transcript);
                    return;
                }
                Err(e) => {
                    eprintln!("llama-ffi runtime error: {e}");
                    process::exit(1);
                }
            }
        }
        #[cfg(not(feature = "llama-ffi"))]
        {
            let _ = (
                model_path,
                cli.draft_model,
                cli.mmproj,
                cli.n_ctx,
                cli.n_gpu_layers,
            );
            eprintln!(
                "error: --model requires compiling with `--features llama-ffi` (and linking libllama)"
            );
            process::exit(2);
        }
    }

    eprintln!("error: specify one of --exec-span, --scripted, or --model");
    print_usage();
    process::exit(2);
}
