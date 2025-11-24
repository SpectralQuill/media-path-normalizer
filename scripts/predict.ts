import { spawn } from "child_process";

const inputPath = process.argv[2];

if (!inputPath) {
    console.error("Usage: npm run predict <file_path>");
    process.exit(1);
}

const pythonProcess = spawn(
    "python",
    ["src/media_path_normalizer.py", "--predict", inputPath],
    { stdio: "inherit" }
);

pythonProcess.on("close", (code) => {
    if (code !== 0) console.error(`Python process exited with code ${code}`);
});
