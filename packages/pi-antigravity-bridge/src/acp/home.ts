import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { bridgeDir } from "../config.js";
import { isPidAlive } from "../mcp-server.js";
import { bridgeServerEntry, bridgeServerName, readGlobalMcpConfig } from "../mcp-registration.js";

function record(value: unknown, label: string): Record<string, unknown> {
	if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error(`${label} must contain a JSON object`);
	return value as Record<string, unknown>;
}

function linkDirectory(source: string, target: string): void {
	fs.symlinkSync(source, target, "junction");
}

/** Staging root for isolated agy homes. The directory name predates the
 *  stream-json engine adopting homes; renaming it would strand existing
 *  installs' unswept dirs, so both engines stage under it. */
export function agyHomeStagingDir(): string {
	return path.join(bridgeDir(), "acp-homes");
}

/** Name of the staged minimal custom agent for ACP lean mode. */
export const LEAN_AGENT_NAME = "pi-bridge-lean";

/** Markdown definition written to `<staged>/antigravity-cli/agents/pi-bridge-lean.md`
 *  when `acp.leanAgent` is enabled. `tools: []` drops Antigravity's native
 *  file/shell/subagent/ask tools; `inheritMcp: true` exposes the session's
 *  own Pi bridge MCP server from `<staged>/config/mcp_config.json` through
 *  `call_mcp_tool`. */
export const LEAN_AGENT_CONTENT = [
	"---",
	`name: ${LEAN_AGENT_NAME}`,
	"description: Minimal ACP host agent that delegates all tools to Pi's MCP bridge",
	"tools: []",
	"inheritMcp: true",
	"---",
	"You are running inside Pi. Follow the Pi system prompt, rules, and project instructions delivered in the user turn.",
	"Use `call_mcp_tool` against the Pi bridge MCP server (`pi-bridge-...`) for all file, shell, and extension tools.",
	"Do not use Antigravity's `manage_task` or artifact workflows unless explicitly asked.",
	"",
].join("\n");

export interface StageAgyHomeOptions {
	geminiHome?: string;
	parentDir?: string;
	/** Dir-name prefix: "acp-home" (ACP engine, default) or "agy-home"
	 *  (stream-json). The sweep accepts both. */
	prefix?: string;
	/** This session's bridge entry, written ENABLED straight into the staged
	 *  config (issue #14). Never ride the suppression marker here: the marker
	 *  hides bridges from an agy reading the GLOBAL config, and a private-home
	 *  agy never reads global - a marker-disabled own entry would break G9
	 *  silently inside our own home. Omit when the bridge is off. */
	ownBridge?: { pid: number; port: number; token: string; tokenHeader: string };
	/** Stage `<staged>/antigravity-cli/agents/pi-bridge-lean.md` without
	 *  mutating the user's real `~/.gemini/antigravity-cli/agents/`. */
	leanAgent?: boolean;
}

/** Isolate a spawned agy from per-pid bridge entries in the global MCP
 *  config: the staged home carries the global servers minus every
 *  pi-bridge-*, plus (optionally) exactly this session's bridge entry. */
export function stageAgyHome(opts: StageAgyHomeOptions = {}): string {
	const geminiHome = opts.geminiHome ?? path.join(os.homedir(), ".gemini");
	const globalConfigDir = path.join(geminiHome, "config");
	const globalMcpPath = path.join(globalConfigDir, "mcp_config.json");
	let config: Record<string, unknown> = { mcpServers: {} };
	try {
		// Tolerant of the CLI's 0-byte fresh-install file and a UTF-8 BOM;
		// only a missing file means "no config at all" (issue #11).
		config = record(readGlobalMcpConfig(globalMcpPath), globalMcpPath);
	} catch (err) {
		if ((err as NodeJS.ErrnoException).code !== "ENOENT") {
			throw new Error(`Cannot isolate inherited MCP config ${globalMcpPath}: ${err instanceof Error ? err.message : String(err)}`);
		}
	}
	const servers = record(config.mcpServers ?? {}, `${globalMcpPath} mcpServers`);
	const filtered: Record<string, unknown> = Object.fromEntries(
		Object.entries(servers).filter(([name]) => !/^pi-bridge(?:-\d+)?$/.test(name)),
	);
	if (opts.ownBridge) {
		filtered[bridgeServerName(opts.ownBridge.pid)] = bridgeServerEntry({ ...opts.ownBridge, disabled: false });
	}

	const parentDir = opts.parentDir ?? agyHomeStagingDir();
	const prefix = opts.prefix ?? "acp-home";
	fs.mkdirSync(parentDir, { recursive: true, mode: 0o700 });
	const staged = fs.mkdtempSync(path.join(parentDir, `${prefix}-${process.pid}-`));
	try {
		fs.mkdirSync(path.join(staged, "config"), { mode: 0o700 });
		fs.writeFileSync(path.join(staged, "config", "mcp_config.json"), JSON.stringify({ ...config, mcpServers: filtered }), { mode: 0o600 });

		const appData = path.join(geminiHome, "antigravity-cli");
		const stagedAppData = path.join(staged, "antigravity-cli");
		if (opts.leanAgent) {
			fs.mkdirSync(stagedAppData, { mode: 0o700 });
			if (fs.existsSync(appData)) {
				for (const entry of fs.readdirSync(appData, { withFileTypes: true })) {
					if (entry.name === "agents") continue;
					const source = path.join(appData, entry.name);
					const target = path.join(stagedAppData, entry.name);
					let stat: fs.Stats | fs.Dirent = entry;
					if (entry.isSymbolicLink()) {
						try {
							stat = fs.statSync(source);
						} catch (err) {
							if ((err as NodeJS.ErrnoException).code === "ENOENT") continue;
							throw err;
						}
					}
					if (stat.isDirectory()) linkDirectory(source, target);
					else fs.symlinkSync(source, target);
				}
			}
			const stagedAgents = path.join(stagedAppData, "agents");
			fs.mkdirSync(stagedAgents, { mode: 0o700 });
			fs.writeFileSync(path.join(stagedAgents, `${LEAN_AGENT_NAME}.md`), LEAN_AGENT_CONTENT, { mode: 0o600 });
		} else if (fs.existsSync(appData)) {
			linkDirectory(appData, stagedAppData);
		}
		const instructions = path.join(geminiHome, "GEMINI.md");
		if (fs.existsSync(instructions)) fs.copyFileSync(instructions, path.join(staged, "GEMINI.md"));
		if (fs.existsSync(globalConfigDir)) {
			for (const entry of fs.readdirSync(globalConfigDir, { withFileTypes: true })) {
				if (entry.name === "mcp_config.json") continue;
				const source = path.join(globalConfigDir, entry.name);
				const target = path.join(staged, "config", entry.name);
				let stat: fs.Stats | fs.Dirent = entry;
				if (entry.isSymbolicLink()) {
					try {
						stat = fs.statSync(source);
					} catch (err) {
						if ((err as NodeJS.ErrnoException).code === "ENOENT") continue;
						throw err;
					}
				}
				if (stat.isDirectory()) linkDirectory(source, target);
				else if (stat.isFile()) fs.copyFileSync(source, target);
			}
		}
		return staged;
	} catch (err) {
		fs.rmSync(staged, { recursive: true, force: true });
		throw err;
	}
}

/** Sweep staged homes whose owning pi process died. Accepts both engine
 *  prefixes; a home staged by the CURRENT process is skipped (it may be in
 *  use by a live driver - process-exit leftovers are the next start's
 *  problem). */
export function sweepStagedAgyHomes(baseDir: string = agyHomeStagingDir(), alive: (pid: number) => boolean = isPidAlive): void {
	let entries: string[];
	try {
		entries = fs.readdirSync(baseDir);
	} catch {
		return;
	}
	for (const name of entries) {
		const match = /^(?:acp|agy)-home-(\d+)-/.exec(name);
		if (!match) continue;
		const pid = Number(match[1]);
		if (pid === process.pid || alive(pid)) continue;
		removeStagedAgyHome(path.join(baseDir, name));
	}
}

/** Add or refresh this session's own bridge entry in an ALREADY-STAGED
 *  home (the bridge was enabled after the first spawn staged the home
 *  without one). Single-writer file (our pid owns the session), plain
 *  write is fine. */
export function writeOwnBridgeEntry(staged: string, entry: { pid: number; port: number; token: string; tokenHeader: string }): void {
	const cfgPath = path.join(staged, "config", "mcp_config.json");
	const cfg = record(readGlobalMcpConfig(cfgPath), cfgPath);
	const servers = record(cfg.mcpServers ?? {}, `${cfgPath} mcpServers`);
	servers[bridgeServerName(entry.pid)] = bridgeServerEntry({ ...entry, disabled: false });
	// Same-dir tmp + rename: agy watches config dirs, so a truncated
	// mid-write read must be impossible (issue #14 review round 3).
	const tmp = `${cfgPath}.tmp-${process.pid}`;
	fs.writeFileSync(tmp, JSON.stringify({ ...cfg, mcpServers: servers }), { mode: 0o600 });
	fs.renameSync(tmp, cfgPath);
}

export function removeStagedAgyHome(staged: string): void {
	const base = path.basename(staged);
	if (!base.startsWith("acp-home-") && !base.startsWith("agy-home-")) return;
	try {
		if (!fs.lstatSync(staged).isDirectory()) return;
		fs.rmSync(staged, { recursive: true, force: true });
	} catch {
		// Connection teardown is best-effort; startup sweeps crash leftovers.
	}
}
