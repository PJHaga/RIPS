use rips::run;

fn main() {
    if let Err(e) = run() {
        eprintln!("rips error: {e}");
        std::process::exit(1);
    }
}
