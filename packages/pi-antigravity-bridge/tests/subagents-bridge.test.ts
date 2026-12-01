import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, test } from "vitest";
import {
	BRIDGE_CHILD_EXTENSION_ID,
	REQUIRED_CHILD_EXTENSIONS_KEY,
	createSubagentChildExtensionRegistration,
	isAntigravityModel,
	type RequiredChildExtensionEntry,
} from "../src/subagents-bridge.js";

const tmpDirs: string[] = [];

function makeTempEntryFile(): string {
	const dir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-subagents-ext-"));
	tmpDirs.push(dir);
	const file = path.join(dir, "index.ts");
	fs.writeFileSync(file, "export default function () {}\n", "utf8");
	return file;
}

function getBySession(): Map<string, readonly RequiredChildExtensionEntry[]> | undefined {
	const reg = (globalThis as Record<PropertyKey, unknown>)[REQUIRED_CHILD_EXTENSIONS_KEY] as
		| { version: number; bySession: Map<string, readonly RequiredChildExtensionEntry[]> }
		| undefined;
	return reg?.bySession;
}

afterEach(() => {
	delete (globalThis as Record<PropertyKey, unknown>)[REQUIRED_CHILD_EXTENSIONS_KEY];
	for (const dir of tmpDirs.splice(0)) {
		fs.rmSync(dir, { recursive: true, force: true });
	}
});

test("isAntigravityModel identifies antigravity provider or agy-bridge api", () => {
	assert.equal(isAntigravityModel({ provider: "antigravity", api: "agy-bridge" }), true);
	assert.equal(isAntigravityModel({ provider: "antigravity" }), true);
	assert.equal(isAntigravityModel({ api: "agy-bridge" }), true);
	assert.equal(isAntigravityModel({ provider: "lumeny-openai", api: "openai-responses" }), false);
	assert.equal(isAntigravityModel(undefined), false);
	assert.equal(isAntigravityModel(null), false);
});

test("registers canonical frozen entry when active, removes on inactive/dispose, and moves across session switches", () => {
	const file = makeTempEntryFile();
	const realFile = fs.realpathSync(file);
	const reg = createSubagentChildExtensionRegistration({ extensionPath: file });

	// Inactive does not register.
	assert.equal(reg.sync("sess-1", false), false);
	assert.equal(getBySession()?.has("sess-1") ?? false, false);

	// Active registers canonical path with strict pi-subagents entry keys only.
	assert.equal(reg.sync("sess-1", true), true);
	assert.equal(reg.registeredSessionId(), "sess-1");
	const entries = getBySession()?.get("sess-1");
	assert.ok(entries && entries.length === 1);
	assert.equal(Object.isFrozen(entries), true);
	assert.equal(Object.isFrozen(entries[0]), true);
	assert.deepEqual(Object.keys(entries[0]).sort(), ["id", "path"]);
	assert.deepEqual(entries[0], { id: BRIDGE_CHILD_EXTENSION_ID, path: realFile });

	// Idempotent re-sync keeps the same frozen entry reference.
	const entryRef = entries[0];
	assert.equal(reg.sync("sess-1", true), true);
	assert.equal(getBySession()?.get("sess-1")?.[0], entryRef);

	// Session switch moves registration to the new sessionId.
	assert.equal(reg.sync("sess-2", true), true);
	assert.equal(getBySession()?.has("sess-1"), false);
	assert.equal(getBySession()?.get("sess-2")?.[0]?.path, realFile);

	// Switching away from antigravity removes the registration.
	assert.equal(reg.sync("sess-2", false), false);
	assert.equal(reg.registeredSessionId(), undefined);
	assert.equal(getBySession()?.has("sess-2"), false);

	// Re-register then dispose.
	assert.equal(reg.sync("sess-3", true), true);
	reg.dispose();
	assert.equal(reg.registeredSessionId(), undefined);
	assert.equal(getBySession()?.has("sess-3"), false);
});

test("merges with other host-required child extensions and preserves them on dispose", () => {
	const otherFile = makeTempEntryFile();
	const bridgeFile = makeTempEntryFile();
	const otherEntry = Object.freeze({ id: "other-host-ext", path: fs.realpathSync(otherFile) });
	(globalThis as Record<PropertyKey, unknown>)[REQUIRED_CHILD_EXTENSIONS_KEY] = {
		version: 1,
		bySession: new Map([["sess-shared", Object.freeze([otherEntry])]]),
	};

	const reg = createSubagentChildExtensionRegistration({ extensionPath: bridgeFile });
	assert.equal(reg.sync("sess-shared", true), true);

	const merged = getBySession()?.get("sess-shared");
	assert.ok(merged && merged.length === 2);
	assert.equal(merged[0], otherEntry);
	assert.equal(merged[1].id, BRIDGE_CHILD_EXTENSION_ID);

	reg.dispose();
	const after = getBySession()?.get("sess-shared");
	assert.ok(after && after.length === 1);
	assert.equal(after[0], otherEntry);
});

test("overlapping reload: stale handle dispose does not remove newer handle registration", () => {
	const bridgeFile = makeTempEntryFile();
	const oldHandle = createSubagentChildExtensionRegistration({ extensionPath: bridgeFile });
	const newHandle = createSubagentChildExtensionRegistration({ extensionPath: bridgeFile });

	assert.equal(oldHandle.sync("sess-reload", true), true);
	assert.equal(newHandle.sync("sess-reload", true), true);
	const liveAfterNew = getBySession()?.get("sess-reload");
	assert.ok(liveAfterNew && liveAfterNew.length === 1);

	// Late shutdown of old module instance must leave new registration intact.
	oldHandle.dispose();
	assert.deepEqual(getBySession()?.get("sess-reload"), liveAfterNew);

	newHandle.dispose();
	assert.equal(getBySession()?.has("sess-reload"), false);
});

test("malformed registry or missing extension file fails soft via onError without throwing", () => {
	const errors: unknown[] = [];
	(globalThis as Record<PropertyKey, unknown>)[REQUIRED_CHILD_EXTENSIONS_KEY] = { version: 99 };
	const file = makeTempEntryFile();
	const reg1 = createSubagentChildExtensionRegistration({
		extensionPath: file,
		onError: (err) => errors.push(err),
	});
	assert.equal(reg1.sync("sess-bad-reg", true), false);
	assert.equal(errors.length, 1);

	delete (globalThis as Record<PropertyKey, unknown>)[REQUIRED_CHILD_EXTENSIONS_KEY];
	const reg2 = createSubagentChildExtensionRegistration({
		extensionPath: path.join(os.tmpdir(), "does-not-exist-agy-bridge-entry.ts"),
		onError: (err) => errors.push(err),
	});
	assert.equal(reg2.sync("sess-missing-file", true), false);
	assert.equal(errors.length, 2);
});
