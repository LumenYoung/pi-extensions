import { describe, test } from "vitest";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { loadConfig, saveConfig } from "../src/config.js";
import { LEAN_AGENT_NAME, removeStagedAgyHome, stageAgyHome } from "../src/acp/home.js";
import { mapUpdate } from "../src/acp/events.js";
import { ACP_LEAN_BUILTINS_NOTE, ACP_LEAN_TOOL_NOTE, ACP_TOOL_NOTE, buildFullPrompt } from "../src/provider.js";
import { AcpDriver } from "../src/acp/driver.js";

function mkTmp(prefix: string): string {
	return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

describe("acp.leanAgent config", () => {
	test("defaults false, round-trips via saveConfig, and honors AGY_ACP_LEAN_AGENT", () => {
		const dir = mkTmp("agy-lean-cfg-");
		const cfgPath = path.join(dir, "config.json");
		const prev = process.env.AGY_ACP_LEAN_AGENT;
		delete process.env.AGY_ACP_LEAN_AGENT;
		try {
			assert.equal(loadConfig(cfgPath).acp.leanAgent, false);
			saveConfig({ acp: { leanAgent: true } }, cfgPath);
			assert.equal(loadConfig(cfgPath).acp.leanAgent, true);
			// Unrelated save preserves leanAgent.
			saveConfig({ digest: false }, cfgPath);
			assert.equal(loadConfig(cfgPath).acp.leanAgent, true);
			// Env override wins over file.
			process.env.AGY_ACP_LEAN_AGENT = "0";
			assert.equal(loadConfig(cfgPath).acp.leanAgent, false);
			process.env.AGY_ACP_LEAN_AGENT = "1";
			saveConfig({ acp: { leanAgent: false } }, cfgPath);
			assert.equal(loadConfig(cfgPath).acp.leanAgent, true);
			delete process.env.AGY_ACP_LEAN_AGENT;
			assert.equal(loadConfig(cfgPath).acp.leanAgent, false);
		} finally {
			if (prev === undefined) delete process.env.AGY_ACP_LEAN_AGENT;
			else process.env.AGY_ACP_LEAN_AGENT = prev;
			fs.rmSync(dir, { recursive: true, force: true });
		}
	});
});

describe("stageAgyHome leanAgent staging", () => {
	test("stages pi-bridge-lean.md and ownBridge without touching real geminiHome/antigravity-cli/agents", () => {
		const geminiHome = mkTmp("agy-lean-home-");
		const parentDir = mkTmp("agy-lean-stage-");
		let staged: string | undefined;
		try {
			fs.mkdirSync(path.join(geminiHome, "config"), { recursive: true });
			fs.writeFileSync(
				path.join(geminiHome, "config", "mcp_config.json"),
				JSON.stringify({ mcpServers: { foreign: { serverUrl: "http://127.0.0.1:1/mcp" }, "pi-bridge-99": { serverUrl: "http://127.0.0.1:2/mcp" } } }),
			);
			fs.mkdirSync(path.join(geminiHome, "antigravity-cli", "agents"), { recursive: true });
			fs.mkdirSync(path.join(geminiHome, "antigravity-cli", "brain"), { recursive: true });
			fs.writeFileSync(path.join(geminiHome, "antigravity-cli", "agents", "user-custom.md"), "user agent");
			fs.writeFileSync(path.join(geminiHome, "antigravity-cli", "oauth.json"), "{}");

			staged = stageAgyHome({
				geminiHome,
				parentDir,
				leanAgent: true,
				ownBridge: { pid: 4242, port: 54321, token: "tok", tokenHeader: "x-bridge-token" },
			});

			const agentPath = path.join(staged, "antigravity-cli", "agents", `${LEAN_AGENT_NAME}.md`);
			assert.ok(fs.existsSync(agentPath), "staged lean agent file exists");
			const md = fs.readFileSync(agentPath, "utf8");
			assert.match(md, /name:\s*pi-bridge-lean/);
			assert.match(md, /tools:\s*\[\]/);
			assert.match(md, /inheritMcp:\s*true/);
			// Real user agents directory is untouched.
			assert.equal(fs.existsSync(path.join(geminiHome, "antigravity-cli", "agents", `${LEAN_AGENT_NAME}.md`)), false);
			// Sibling entries from antigravity-cli are symlinked.
			assert.ok(fs.existsSync(path.join(staged, "antigravity-cli", "brain")));
			assert.ok(fs.existsSync(path.join(staged, "antigravity-cli", "oauth.json")));
			// Staged mcp_config.json strips foreign pi-bridge-* and writes ownBridge.
			const mcpCfg = JSON.parse(fs.readFileSync(path.join(staged, "config", "mcp_config.json"), "utf8")) as {
				mcpServers: Record<string, { serverUrl?: string; disabled?: boolean }>;
			};
			assert.ok(mcpCfg.mcpServers.foreign);
			assert.equal(mcpCfg.mcpServers["pi-bridge-99"], undefined);
			assert.equal(mcpCfg.mcpServers["pi-bridge-4242"]?.serverUrl, "http://127.0.0.1:54321/mcp");
			assert.equal(mcpCfg.mcpServers["pi-bridge-4242"]?.disabled, false);
		} finally {
			if (staged) removeStagedAgyHome(staged);
			fs.rmSync(geminiHome, { recursive: true, force: true });
			fs.rmSync(parentDir, { recursive: true, force: true });
		}
	});
});

describe("acp/events call_mcp_tool mapping", () => {
	test("recognizes call_mcp_tool for pi-bridge-* and unwraps PascalCase Arguments", () => {
		const start = mapUpdate({
			sessionUpdate: "tool_call",
			toolCallId: "tc-1",
			name: "call_mcp_tool",
			status: "pending",
			rawInput: { ServerName: "pi-bridge-123", ToolName: "read", Arguments: { path: "README.md" } },
		});
		assert.deepEqual(start, {
			kind: "tool_start",
			toolCallId: "tc-1",
			name: "read",
			args: { path: "README.md" },
			mcpServer: "pi-bridge-123",
			diff: undefined,
		});

		const done = mapUpdate({
			sessionUpdate: "tool_call_update",
			toolCallId: "tc-1",
			name: "call_mcp_tool",
			status: "completed",
			rawInput: { ServerName: "pi-bridge-123", ToolName: "read", Arguments: { path: "README.md" } },
			content: [{ type: "content", content: { type: "text", text: "ok" } }],
		});
		assert.deepEqual(done, {
			kind: "tool_done",
			toolCallId: "tc-1",
			output: "ok",
			mcpServer: "pi-bridge-123",
		});

		const viaArgsField = mapUpdate({
			sessionUpdate: "tool_call",
			toolCallId: "tc-3",
			name: "call_mcp_tool",
			status: "pending",
			args: { ServerName: "pi-bridge-123", ToolName: "bash", Arguments: { command: "pwd" } },
		});
		assert.deepEqual(viaArgsField, {
			kind: "tool_start",
			toolCallId: "tc-3",
			name: "bash",
			args: { command: "pwd" },
			mcpServer: "pi-bridge-123",
			diff: undefined,
		});

		const foreign = mapUpdate({
			sessionUpdate: "tool_call",
			toolCallId: "tc-2",
			name: "call_mcp_tool",
			status: "pending",
			rawInput: { ServerName: "other-mcp", ToolName: "query", Arguments: { q: "x" } },
		});
		assert.ok(foreign && foreign.kind === "tool_start");
		if (foreign.kind === "tool_start") {
			assert.equal(foreign.name, "call_mcp_tool");
			assert.equal(foreign.mcpServer, undefined);
		}
	});
});

describe("buildFullPrompt acpLeanAgent note", () => {
	test("emits ACP_LEAN_TOOL_NOTE with accurate bridge utility schemas and gates builtins note", () => {
		const withBuiltins = buildFullPrompt("SYS", "", "hello", { acpToolsDirect: true, acpLeanAgent: true, acpLeanBuiltins: true });
		assert.equal(withBuiltins.includes(ACP_LEAN_TOOL_NOTE), true);
		assert.equal(withBuiltins.includes(ACP_LEAN_BUILTINS_NOTE), true);
		assert.equal(withBuiltins.includes(ACP_TOOL_NOTE), false);
		assert.equal(withBuiltins.includes("arguments_json"), true);
		assert.equal(withBuiltins.includes("names:"), true);

		const codemodeOnly = buildFullPrompt("SYS", "", "hello", { codemodeOnly: true, acpLeanAgent: true, acpLeanBuiltins: false });
		assert.equal(codemodeOnly.includes(ACP_LEAN_TOOL_NOTE), true);
		assert.equal(codemodeOnly.includes(ACP_LEAN_BUILTINS_NOTE), false);
	});
});

describe("AcpDriver leanAgent spawn and recycle", () => {
	test("passes --agent pi-bridge-lean, omits session/new mcpServers, and recycles when toggled", async () => {
		const dir = mkTmp("agy-lean-drv-");
		const script = path.join(dir, "fake-acp.mjs");
		const logFile = path.join(dir, "calls.jsonl");
		fs.writeFileSync(
			script,
			`
import fs from "node:fs";
import readline from "node:readline";
const logFile = process.env.FAKE_LOG;
fs.appendFileSync(logFile, JSON.stringify({ event: "spawn", argv: process.argv.slice(2) }) + "\\n");
const rl = readline.createInterface({ input: process.stdin });
rl.on("line", (line) => {
  if (!line.trim()) return;
  const msg = JSON.parse(line);
  if (msg.method === "initialize") {
    process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: { protocolVersion: 1, agentInfo: { name: "fake", version: "1.0" } } }) + "\\n");
  } else if (msg.method === "session/new") {
    fs.appendFileSync(logFile, JSON.stringify({ event: "session/new", mcpServers: msg.params?.mcpServers }) + "\\n");
    process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: { sessionId: "s-" + process.pid } }) + "\\n");
  } else if (msg.method === "session/set_config_option") {
    process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: {} }) + "\\n");
  } else if (msg.method === "session/prompt") {
    process.stdout.write(JSON.stringify({ jsonrpc: "2.0", method: "session/update", params: { sessionId: msg.params.sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "ok" } } } }) + "\\n");
    process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } }) + "\\n");
  }
});
`,
		);

		let lean = true;
		const driver = new AcpDriver({
			bin: process.execPath,
			binArgs: [script],
			extraEnv: { FAKE_LOG: logFile },
			leanAgent: () => lean,
			ownBridge: () => ({ pid: process.pid, port: 45678, token: "t", tokenHeader: "x-bridge-token" }),
			mcpServers: () => [{ name: "pi-bridge", type: "http", url: "http://127.0.0.1:45678/mcp", headers: [] }],
		});

		try {
			const h1 = await driver.run({ cwd: dir, model: "gemini-4-neon", effort: "high", mode: "accept-edits", skipPermissions: true, prompt: "first" });
			await h1.outcome;

			// Flip leanAgent off: next turn must recycle and drop --agent + send session/new mcpServers.
			lean = false;
			const h2 = await driver.run({ cwd: dir, model: "gemini-4-neon", effort: "high", mode: "accept-edits", skipPermissions: true, prompt: "second" });
			await h2.outcome;

			const events = fs.readFileSync(logFile, "utf8").trim().split("\n").map((l) => JSON.parse(l) as Record<string, unknown>);
			const spawns = events.filter((e) => e.event === "spawn");
			const news = events.filter((e) => e.event === "session/new");
			assert.equal(spawns.length, 2);
			assert.ok((spawns[0]!.argv as string[]).includes("--agent"));
			assert.ok((spawns[0]!.argv as string[]).includes(LEAN_AGENT_NAME));
			assert.deepEqual(news[0]!.mcpServers, []);

			assert.equal((spawns[1]!.argv as string[]).includes("--agent"), false);
			assert.equal((news[1]!.mcpServers as unknown[]).length, 1);
		} finally {
			await driver.close("shutdown");
			fs.rmSync(dir, { recursive: true, force: true });
		}
	});
});
