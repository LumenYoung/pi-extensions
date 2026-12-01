// Integration with pi-subagents' host-required child extension registry.
//
// When a Pi session is using an antigravity/* model, registering the bridge's
// entry file under `Symbol.for("pi-subagents.required-child-extensions.v1")`
// ensures both foreground (in-process, no ambient extensions) and background
// (separate process, no parent `-e` forwarding) native Pi subagents load
// pi-antigravity-bridge and join bridgeRealm() with their own Member,
// AcpDriver, staged home, and MCP route token instead of failing or colliding
// with the parent turn.
//
// We intentionally omit `requireForAllRunners` so external CLI runners
// (claude/codex) and remote machines remain admitted, and we only hold the
// registration while the session's active model belongs to antigravity.

import fs from "node:fs";
import path from "node:path";

export const REQUIRED_CHILD_EXTENSIONS_KEY = Symbol.for("pi-subagents.required-child-extensions.v1");
export const BRIDGE_CHILD_EXTENSION_ID = "pi-antigravity-bridge";

const ID_PATTERN = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const MAX_REQUIRED_EXTENSIONS = 32;
const MAX_PATH_BYTES = 4096;
const MAX_SESSION_ID_LENGTH = 256;

export interface RequiredChildExtensionEntry {
	readonly id: string;
	readonly path: string;
	readonly requireForAllRunners?: true;
}

interface RequiredChildExtensionRegistry {
	readonly version: 1;
	readonly bySession: Map<string, readonly RequiredChildExtensionEntry[]>;
}

export interface SubagentChildExtensionOptions {
	/** Path to the bridge extension entry file (e.g. fileURLToPath(import.meta.url)). */
	extensionPath: string;
	/** Stable extension id registered in pi-subagents (default: "pi-antigravity-bridge"). */
	id?: string;
	/** Optional error reporter for non-fatal registry/path failures. */
	onError?: (err: unknown) => void;
}

export interface SubagentChildExtensionRegistration {
	/** Register when active && valid sessionId; unregister otherwise. Returns true when registered. */
	sync(sessionId: string | undefined, active: boolean): boolean;
	/** Remove this handle's registration if still active. */
	dispose(): void;
	/** Currently registered sessionId for this handle, if any. */
	registeredSessionId(): string | undefined;
}

export function isAntigravityModel(model: { api?: string; provider?: string } | undefined | null): boolean {
	return model?.api === "agy-bridge" || model?.provider === "antigravity";
}

function isValidSessionId(sessionId: string | undefined): sessionId is string {
	return (
		typeof sessionId === "string" &&
		sessionId.length > 0 &&
		sessionId.trim() === sessionId &&
		sessionId.length <= MAX_SESSION_ID_LENGTH &&
		!sessionId.includes("\0")
	);
}

function getRegistry(onError?: (err: unknown) => void): RequiredChildExtensionRegistry | null {
	const root = globalThis as Record<PropertyKey, unknown>;
	const existing = root[REQUIRED_CHILD_EXTENSIONS_KEY];
	if (existing === undefined) {
		const created: RequiredChildExtensionRegistry = { version: 1, bySession: new Map() };
		root[REQUIRED_CHILD_EXTENSIONS_KEY] = created;
		return created;
	}
	if (
		!existing ||
		typeof existing !== "object" ||
		!("version" in existing) ||
		(existing as { version: unknown }).version !== 1 ||
		!("bySession" in existing) ||
		!((existing as { bySession: unknown }).bySession instanceof Map)
	) {
		onError?.(new Error("Malformed or unsupported pi-subagents required child extension registry."));
		return null;
	}
	return existing as RequiredChildExtensionRegistry;
}

function canonicalizeExtensionPath(rawPath: string): string {
	if (!rawPath || !rawPath.trim() || rawPath.includes("\0") || Buffer.byteLength(rawPath, "utf8") > MAX_PATH_BYTES) {
		throw new Error("Invalid bridge extension path for subagent registration.");
	}
	const resolved = fs.realpathSync(path.resolve(rawPath));
	if (!fs.statSync(resolved).isFile()) {
		throw new Error(`Bridge extension path is not a file: ${resolved}`);
	}
	if (Buffer.byteLength(resolved, "utf8") > MAX_PATH_BYTES || resolved.includes("\0")) {
		throw new Error("Canonical bridge extension path exceeds pi-subagents path limits.");
	}
	return resolved;
}

export function createSubagentChildExtensionRegistration(
	options: SubagentChildExtensionOptions,
): SubagentChildExtensionRegistration {
	const id = options.id ?? BRIDGE_CHILD_EXTENSION_ID;
	if (!ID_PATTERN.test(id)) {
		throw new Error(`Invalid subagent child extension id: ${id}`);
	}

	let canonicalPath: string | null = null;
	let currentSessionId: string | undefined;
	let ownedEntry: RequiredChildExtensionEntry | null = null;

	const dispose = (): void => {
		const sid = currentSessionId;
		const entry = ownedEntry;
		currentSessionId = undefined;
		ownedEntry = null;
		if (!sid || !entry) return;
		const store = getRegistry(options.onError);
		if (!store) return;
		const existing = store.bySession.get(sid);
		if (!Array.isArray(existing) || !existing.includes(entry)) return;
		const remaining = existing.filter((item) => item !== entry);
		if (remaining.length === 0) store.bySession.delete(sid);
		else store.bySession.set(sid, Object.freeze(remaining));
	};

	const sync = (sessionId: string | undefined, active: boolean): boolean => {
		if (!active || !isValidSessionId(sessionId)) {
			dispose();
			return false;
		}
		const store = getRegistry(options.onError);
		if (!store) {
			currentSessionId = undefined;
			ownedEntry = null;
			return false;
		}
		if (currentSessionId === sessionId && ownedEntry) {
			const live = store.bySession.get(sessionId);
			if (Array.isArray(live) && live.includes(ownedEntry)) return true;
		}
		dispose();

		try {
			canonicalPath ??= canonicalizeExtensionPath(options.extensionPath);
		} catch (err) {
			options.onError?.(err);
			return false;
		}

		const existing = store.bySession.get(sessionId);
		const preserved = Array.isArray(existing)
			? existing.filter((item) => item.id !== id && item.path !== canonicalPath)
			: [];
		if (preserved.length >= MAX_REQUIRED_EXTENSIONS) {
			options.onError?.(
				new Error(`pi-subagents required child extension limit (${MAX_REQUIRED_EXTENSIONS}) reached for session '${sessionId}'.`),
			);
			return false;
		}

		// Entry objects MUST contain only `id` and `path` (strictly validated by pi-subagents).
		const entry: RequiredChildExtensionEntry = Object.freeze({ id, path: canonicalPath });
		store.bySession.set(sessionId, Object.freeze([...preserved, entry]));
		currentSessionId = sessionId;
		ownedEntry = entry;
		return true;
	};

	return {
		sync,
		dispose,
		registeredSessionId: () => currentSessionId,
	};
}
