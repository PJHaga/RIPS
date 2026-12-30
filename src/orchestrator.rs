use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// RIPS — Rust-based Inference model Preparation System.
///
/// A CLI tool that compresses extremely large LLM models using a
/// multi-step, activation- and importance-aware pipeline.
///
/// The Rust binary is a thin orchestrator: it parses the CLI, locates the
/// Python preparation backend (under `python/` next to the executable), and
/// dispatches subcommands to it as subprocesses. All model loading,
/// compression, fine-tuning, and distillation happens in Python.
#[derive(Parser, Debug)]
#[command(name = "rips", version = VERSION, about = "RIPS — Rust-based Inference model Preparation System")]
struct Cli {
    #[command(subcommand)]
    command: Commands,

    /// Path to the Python backend package directory (default: ./python relative to executable)
    #[arg(long = "python-backend", env = "RIPS_PYTHON_BACKEND", value_name = "DIR")]
    python_backend: Option<PathBuf>,

    /// Python interpreter to use (default: "python")
    #[arg(long = "python", env = "RIPS_PYTHON", default_value = "python")]
    python: String,

    /// Enable verbose logging
    #[arg(short = 'v', long = "verbose", global = true)]
    verbose: bool,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Run the full compression pipeline end-to-end.
    Compress {
        /// Input model path (GGUF or Safetensors)
        #[arg(value_name = "INPUT")]
        input: PathBuf,

        /// Output model path (GGUF or Safetensors)
        #[arg(value_name = "OUTPUT")]
        output: PathBuf,

        /// Comma-separated list of stages to run (default: all)
        #[arg(long = "stages", value_name = "STAGES")]
        stages: Option<String>,

        /// Runtime dataset (Hugging Face id or local .csv/.json path)
        #[arg(long = "dataset", value_name = "DATASET")]
        dataset: Option<String>,

        /// Teacher model id for distillation (default: use a larger variant of input)
        #[arg(long = "teacher", value_name = "TEACHER")]
        teacher: Option<String>,

        /// Resume from this checkpoint directory
        #[arg(long = "resume", value_name = "CHECKPOINT")]
        resume: Option<PathBuf>,

        /// Maximum reconstruction error budget per stage (0.0 = disabled)
        #[arg(long = "error-budget", default_value = "0.05")]
        error_budget: f32,

        /// Use unsloth for fine-tuning/distillation if available
        #[arg(long = "unsloth", default_value = "true")]
        unsloth: bool,

        /// Stream tensors from the mmap'd model file instead of loading all at once
        #[arg(long = "stream", default_value = "false")]
        stream: bool,

        /// Device to offload resident tensors to after each stage (cpu|cuda)
        #[arg(long = "offload-device", default_value = "cpu")]
        offload_device: String,
    },

    /// Run activation/importance analysis on a model.
    Analyze {
        /// Input model path
        #[arg(value_name = "INPUT")]
        input: PathBuf,

        /// Runtime dataset (Hugging Face id or local .csv/.json path)
        #[arg(long = "dataset", value_name = "DATASET")]
        dataset: Option<String>,
    },

    /// Fine-tune a compressed model on the runtime dataset.
    Finetune {
        /// Input model path
        #[arg(value_name = "INPUT")]
        input: PathBuf,

        /// Output model path
        #[arg(value_name = "OUTPUT")]
        output: PathBuf,

        /// Runtime dataset (Hugging Face id or local .csv/.json path)
        #[arg(long = "dataset", value_name = "DATASET")]
        dataset: Option<String>,

        /// Use unsloth if available
        #[arg(long = "unsloth", default_value = "true")]
        unsloth: bool,
    },

    /// Distill a teacher model into a student model.
    Distill {
        /// Teacher model path or id
        #[arg(value_name = "TEACHER")]
        teacher: PathBuf,

        /// Student model path
        #[arg(value_name = "STUDENT")]
        student: PathBuf,

        /// Output model path
        #[arg(value_name = "OUTPUT")]
        output: PathBuf,

        /// Runtime dataset (Hugging Face id or local .csv/.json path)
        #[arg(long = "dataset", value_name = "DATASET")]
        dataset: Option<String>,

        /// Use unsloth if available
        #[arg(long = "unsloth", default_value = "true")]
        unsloth: bool,
    },

    /// Export a model to GGUF and/or Safetensors.
    Export {
        /// Input model path
        #[arg(value_name = "INPUT")]
        input: PathBuf,

        /// Output path
        #[arg(value_name = "OUTPUT")]
        output: PathBuf,

        /// Format: gguf, safetensors, or both
        #[arg(long = "format", default_value = "both")]
        format: String,
    },

    /// Run the pipeline with checkpointing/resume support.
    Pipeline {
        /// Input model path
        #[arg(value_name = "INPUT")]
        input: PathBuf,

        /// Output model path
        #[arg(value_name = "OUTPUT")]
        output: PathBuf,

        /// Checkpoint directory
        #[arg(long = "checkpoint-dir", default_value = "./rips_checkpoints")]
        checkpoint_dir: PathBuf,

        /// Runtime dataset (Hugging Face id or local .csv/.json path)
        #[arg(long = "dataset", value_name = "DATASET")]
        dataset: Option<String>,

        /// Teacher model for distillation
        #[arg(long = "teacher", value_name = "TEACHER")]
        teacher: Option<String>,

        /// Resume from a specific checkpoint stage
        #[arg(long = "resume-from", value_name = "STAGE")]
        resume_from: Option<String>,

        /// Use unsloth if available
        #[arg(long = "unsloth", default_value = "true")]
        unsloth: bool,

        /// Stream tensors from the mmap'd model file instead of loading all at once
        #[arg(long = "stream", default_value = "false")]
        stream: bool,

        /// Device to offload resident tensors to after each stage (cpu|cuda)
        #[arg(long = "offload-device", default_value = "cpu")]
        offload_device: String,
    },
}

fn main_cli() -> Result<()> {
    let cli = Cli::parse();

    // Locate the Python backend
    let backend_dir = cli
        .python_backend
        .unwrap_or_else(|| default_backend_dir());
    if cli.verbose {
        eprintln!("[rips] Python backend: {}", backend_dir.display());
    }

    // Build the command to invoke the Python backend
    let mut cmd = Command::new(&cli.python);
    cmd.arg("-m")
        .arg("rips_python.cli")
        .current_dir(&backend_dir)
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());

    match &cli.command {
        Commands::Compress {
            input,
            output,
            stages,
            dataset,
            teacher,
            resume,
            error_budget,
            unsloth,
            stream,
            offload_device,
        } => {
            cmd.arg("compress");
            cmd.arg(input).arg(output);
            if let Some(s) = stages { cmd.arg("--stages").arg(s); }
            if let Some(d) = dataset { cmd.arg("--dataset").arg(d); }
            if let Some(t) = teacher { cmd.arg("--teacher").arg(t); }
            if let Some(r) = resume { cmd.arg("--resume").arg(r); }
            cmd.arg("--error-budget").arg(error_budget.to_string());
            cmd.arg("--unsloth").arg(unsloth.to_string());
            cmd.arg("--stream").arg(stream.to_string());
            cmd.arg("--offload-device").arg(&offload_device);
        }
        Commands::Analyze { input, dataset } => {
            cmd.arg("analyze");
            cmd.arg(input);
            if let Some(d) = dataset { cmd.arg("--dataset").arg(d); }
        }
        Commands::Finetune {
            input,
            output,
            dataset,
            unsloth,
        } => {
            cmd.arg("finetune");
            cmd.arg(input).arg(output);
            if let Some(d) = dataset { cmd.arg("--dataset").arg(d); }
            cmd.arg("--unsloth").arg(unsloth.to_string());
        }
        Commands::Distill {
            teacher,
            student,
            output,
            dataset,
            unsloth,
        } => {
            cmd.arg("distill");
            cmd.arg(teacher).arg(student).arg(output);
            if let Some(d) = dataset { cmd.arg("--dataset").arg(d); }
            cmd.arg("--unsloth").arg(unsloth.to_string());
        }
        Commands::Export {
            input,
            output,
            format,
        } => {
            cmd.arg("export");
            cmd.arg(input).arg(output).arg("--format").arg(format);
        }
        Commands::Pipeline {
            input,
            output,
            checkpoint_dir,
            dataset,
            teacher,
            resume_from,
            unsloth,
            stream,
            offload_device,
        } => {
            cmd.arg("pipeline");
            cmd.arg(input).arg(output);
            cmd.arg("--checkpoint-dir").arg(checkpoint_dir);
            if let Some(d) = dataset { cmd.arg("--dataset").arg(d); }
            if let Some(t) = teacher { cmd.arg("--teacher").arg(t); }
            if let Some(r) = resume_from { cmd.arg("--resume-from").arg(r); }
            cmd.arg("--unsloth").arg(unsloth.to_string());
            cmd.arg("--stream").arg(stream.to_string());
            cmd.arg("--offload-device").arg(&offload_device);
        }
    }

    if cli.verbose {
        eprintln!("[rips] Dispatching: {} {}", cmd.get_program().to_string_lossy(), cmd.get_args().map(|a| a.to_string_lossy()).collect::<Vec<_>>().join(" "));
    }

    let status = cmd.spawn().context("failed to spawn Python backend")?.wait()?;
    if status.success() {
        Ok(())
    } else {
        anyhow::bail!("Python backend exited with status: {status}");
    }
}

/// Default Python backend directory: `python/` next to the executable.
fn default_backend_dir() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|p| p.to_path_buf()))
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_default())
        .join("python")
}

// Entrypoint called by main.rs via rips::run()
pub fn run() -> Result<()> {
    main_cli()
}

const VERSION: &str = env!("CARGO_PKG_VERSION");
