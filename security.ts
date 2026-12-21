import crypto from "node:crypto";
import type { NextFunction, Request, Response } from "express";
import { settings } from "./config.ts";
import { loadDb, newUuid, saveDb, type UserRecord } from "./db.ts";

export interface AuthenticatedRequest extends Request {
  user?: UserRecord;
}

export function hashPassword(password: string): string {
  const salt = crypto.randomBytes(16).toString("hex");
  const derived = crypto.scryptSync(password, salt, 64).toString("hex");
  return `scrypt$${salt}$${derived}`;
}

export function verifyPassword(password: string, stored: string): boolean {
  try {
    const parts = stored.split("$");
    if (parts.length !== 3 || parts[0] !== "scrypt") return false;
    const salt = parts[1];
    const expected = Buffer.from(parts[2], "hex");
    const actual = crypto.scryptSync(password, salt, 64);
    if (actual.length !== expected.length) return false;
    return crypto.timingSafeEqual(actual, expected);
  } catch {
    return false;
  }
}

function base64UrlEncode(input: Buffer | string): string {
  return Buffer.from(input)
    .toString("base64")
    .replaceAll("+", "-")
    .replaceAll("/", "_")
    .replaceAll("=", "");
}

function base64UrlDecode(input: string): string {
  const padded = input.replaceAll("-", "+").replaceAll("_", "/") + "=".repeat((4 - (input.length % 4)) % 4);
  return Buffer.from(padded, "base64").toString("utf-8");
}

export function createAccessToken(user: UserRecord): string {
  const now = Math.floor(Date.now() / 1000);
  const header = base64UrlEncode(JSON.stringify({ alg: "HS256", typ: "JWT" }));
  const payload = base64UrlEncode(
    JSON.stringify({
      sub: user.id,
      email: user.email,
      role: user.role,
      iat: now,
      exp: now + settings.accessTokenTtlSec,
    })
  );
  const sig = crypto
    .createHmac("sha256", settings.jwtSecret)
    .update(`${header}.${payload}`)
    .digest();
  return `${header}.${payload}.${base64UrlEncode(sig)}`;
}

export function verifyAccessToken(token: string): { sub: string; email: string; role: string } | null {
  try {
    const parts = token.split(".");
    if (parts.length !== 3) return null;
    const [header, payload, sigB64] = parts;
    const expectedSig = base64UrlEncode(
      crypto.createHmac("sha256", settings.jwtSecret).update(`${header}.${payload}`).digest()
    );
    const a = Buffer.from(sigB64);
    const b = Buffer.from(expectedSig);
    if (a.length !== b.length || !crypto.timingSafeEqual(a, b)) return null;
    const decoded = JSON.parse(base64UrlDecode(payload)) as { sub: string; email: string; role: string; exp: number };
    if (!decoded.exp || decoded.exp < Math.floor(Date.now() / 1000)) return null;
    return decoded;
  } catch {
    return null;
  }
}

export function encryptBuffer(plain: Buffer): Buffer {
  const iv = crypto.randomBytes(12);
  const cipher = crypto.createCipheriv("aes-256-gcm", settings.aesKey, iv);
  const encrypted = Buffer.concat([cipher.update(plain), cipher.final()]);
  const tag = cipher.getAuthTag();
  return Buffer.concat([iv, tag, encrypted]);
}

export function decryptBuffer(payload: Buffer): Buffer {
  const iv = payload.subarray(0, 12);
  const tag = payload.subarray(12, 28);
  const ciphertext = payload.subarray(28);
  const decipher = crypto.createDecipheriv("aes-256-gcm", settings.aesKey, iv);
  decipher.setAuthTag(tag);
  return Buffer.concat([decipher.update(ciphertext), decipher.final()]);
}

export function requireAuth(req: AuthenticatedRequest, res: Response, next: NextFunction): void {
  const header = req.headers.authorization || "";
  const token = header.startsWith("Bearer ") ? header.slice(7).trim() : "";
  if (!token) {
    res.status(401).json({ detail: "Authentication required" });
    return;
  }
  const claims = verifyAccessToken(token);
  if (!claims) {
    res.status(401).json({ detail: "Invalid or expired token" });
    return;
  }
  const db = loadDb();
  const user = db.users.find((u) => u.id === claims.sub && u.is_active);
  if (!user) {
    res.status(401).json({ detail: "User account not found or inactive" });
    return;
  }
  req.user = user;
  next();
}

export function requireAdmin(req: AuthenticatedRequest, res: Response, next: NextFunction): void {
  requireAuth(req, res, () => {
    if (req.user?.role !== "admin") {
      res.status(403).json({ detail: "Administrator privileges required" });
      return;
    }
    next();
  });
}

export function writeAuditLog(
  action: string,
  userId: string | null = null,
  resourceType: string | null = null,
  resourceId: string | null = null,
  details: string | null = null,
  req?: Request
): void {
  const db = loadDb();
  const ip = req?.ip || req?.socket?.remoteAddress || null;
  db.audit_logs.unshift({
    id: newUuid(),
    user_id: userId,
    action,
    resource_type: resourceType,
    resource_id: resourceId,
    details,
    ip_address: ip,
    created_at: new Date().toISOString(),
  });
  if (db.audit_logs.length > 500) {
    db.audit_logs = db.audit_logs.slice(0, 500);
  }
  saveDb(db);
}

export function seedDefaultAccounts(): void {
  const db = loadDb();
  let changed = false;
  if (!db.users.some((u) => u.email === settings.defaultAdminEmail)) {
    db.users.push({
      id: newUuid(),
      email: settings.defaultAdminEmail,
      full_name: "System Administrator",
      password_hash: hashPassword(settings.defaultAdminPassword),
      role: "admin",
      is_active: true,
      created_at: new Date().toISOString(),
    });
    changed = true;
  }
  if (!db.users.some((u) => u.email === settings.defaultUserEmail)) {
    db.users.push({
      id: newUuid(),
      email: settings.defaultUserEmail,
      full_name: "Neuroradiology Researcher",
      password_hash: hashPassword(settings.defaultUserPassword),
      role: "user",
      is_active: true,
      created_at: new Date().toISOString(),
    });
    changed = true;
  }
  if (changed) saveDb(db);
}
