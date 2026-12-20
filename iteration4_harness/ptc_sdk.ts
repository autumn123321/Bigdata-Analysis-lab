import { execFileSync } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const TOOL_CLI = path.join(__dirname, "tool_cli.py");

function runPythonTool(toolName: string, genre: string): any {
  const outputDir = process.env.PTC_OUTPUT_DIR;
  const callLog = process.env.PTC_CALL_LOG || "";
  if (!outputDir) {
    throw new Error("PTC_OUTPUT_DIR environment variable is not set");
  }
  const args = [TOOL_CLI, toolName, genre, outputDir];
  if (callLog) {
    args.push("--call-log", callLog);
  }
  const stdout = execFileSync("python", args, {
    encoding: "utf-8",
    maxBuffer: 50 * 1024 * 1024,
  });
  return JSON.parse(stdout);
}

export async function evaluateDimReduction(genre: string): Promise<any> {
  return runPythonTool("evaluate_dim_reduction", genre);
}

export async function evaluateClustering(genre: string): Promise<any> {
  return runPythonTool("evaluate_clustering", genre);
}
