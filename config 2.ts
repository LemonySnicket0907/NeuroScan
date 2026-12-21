import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import dotenv from "dotenv";

dotenv.config();

const STORAGE_ROOT = path.resolve(process.cwd(), "data", "storage");
const DB_FILE = path.resolve(process.cwd(), "data", "neuroscan_db.json");

function ensureStorageDirs(): void {
  fs.mkdirSync(STORAGE_ROOT, { recursive: true });
  for (const sub of ["scans", "datasets", "models", "reports"]) {
    fs.mkdirSync(path.join(STORAGE_ROOT, sub), { recursive: true });
  }
}

function loadOrCreateAesKey(): Buffer {
  ensureStorageDirs();
  const envKey = process.env.STORAGE_AES_KEY?.trim();
  if (envKey) {
    try {
      const buf = Buffer.from(envKey, "hex");
      if (buf.length === 32) return buf;
      const b64 = Buffer.from(envKey, "base64");
      if (b64.length === 32) return b64;
    } catch {
      // fall through to persisted key file
    }
  }
  const keyFile = path.join(STORAGE_ROOT, ".aes.key");
  if (fs.existsSync(keyFile)) {
    const raw = fs.readFileSync(keyFile, "utf-8").trim();
    const buf = Buffer.from(raw, "hex");
    if (buf.length === 32) return buf;
  }
  const generated = crypto.randomBytes(32);
  fs.writeFileSync(keyFile, generated.toString("hex"), { mode: 0o600 });
  return generated;
}

// Authentication credentials must be supplied privately by the host or a
// local, untracked .env file. Never fall back to credentials in source code.
function requireEnv(name: string, minimumLength = 1): string {
  const value = process.env[name];
  if (!value || value.trim().length < minimumLength) {
    throw new Error(`Missing or invalid environment variable: ${name}`);
  }
  return value;
}

export const settings = {
  appName: "NeuroScan AI — Brain MRI Tumour Classification",
  port: Number(process.env.PORT || 3000),
  jwtSecret: requireEnv("JWT_SECRET", 32),
  accessTokenTtlSec: 60 * 60 * 12,
  storageRoot: STORAGE_ROOT,
  dbFile: DB_FILE,
  aesKey: loadOrCreateAesKey(),
  defaultAdminEmail: requireEnv("DEFAULT_ADMIN_EMAIL"),
  defaultAdminPassword: requireEnv("DEFAULT_ADMIN_PASSWORD", 12),
  defaultUserEmail: requireEnv("DEFAULT_RESEARCHER_EMAIL"),
  defaultUserPassword: requireEnv("DEFAULT_RESEARCHER_PASSWORD", 12),
  dataRetentionDays: Number(process.env.DATA_RETENTION_DAYS || 30),
  enableLocalDemoAccess:
    process.env.ENABLE_LOCAL_DEMO_ACCESS !== "false" && process.env.NODE_ENV !== "production",
  cnnInferenceUrl: process.env.CNN_INFERENCE_URL?.trim() || null,
};
