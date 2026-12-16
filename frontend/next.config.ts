import type { NextConfig } from "next";

// Building for the desktop app (Tauri sets this): the shell hands out the
// engine's address and key at run time, so keep .env.local out of the bundle.
if (process.env.TAURI_ENV_PLATFORM && process.env.NODE_ENV === "production") {
  process.env.NEXT_PUBLIC_API_URL = "";
  process.env.NEXT_PUBLIC_SAFESPACE_KEY = "";
}

// A static export: the desktop app bundles the files, there is no Node server.
const nextConfig: NextConfig = {
  output: "export",
  images: { unoptimized: true },
  // `next dev` shows its own badge over the corner of the app.
  devIndicators: false,
};

export default nextConfig;
