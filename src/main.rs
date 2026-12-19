use mindfall::schema::{MEMORIES_TABLE, MEMORY_STATS_TABLE, RECALL_TELEMETRY_TABLE};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("--version") | Some("-V") => {
            println!("mindfall {}", env!("CARGO_PKG_VERSION"));
        }
        _ => {
            println!(
                "Mindfall {} (native Rust + MongrelDB core)",
                env!("CARGO_PKG_VERSION")
            );
            println!(
                "Tables: {}, {}, {}",
                MEMORIES_TABLE, MEMORY_STATS_TABLE, RECALL_TELEMETRY_TABLE
            );
        }
    }
}
