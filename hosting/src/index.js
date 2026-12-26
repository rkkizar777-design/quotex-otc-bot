const DASH_HEADERS = {
  "content-type": "text/html; charset=utf-8",
  "cache-control": "no-store",
};

const CORS = {
  "access-control-allow-origin": "*",
  "access-control-allow-methods": "GET, POST, OPTIONS",
  "access-control-allow-headers": "Content-Type",
};

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: CORS });
    }
    if (url.pathname === "/health") {
      return Response.json({ ok: true, service: "otc-bot", ts: Date.now() }, { headers: CORS });
    }
    if (url.pathname === "/api/state") {
      const sources = [
        env.BACKEND_URL ? env.BACKEND_URL.replace(/\/$/, "") + "/api/state" : "",
        env.STATE_URL || "",
      ].filter(Boolean);
      if (!sources.length) {
        return Response.json({ running: false, error: "STATE_URL/BACKEND_URL not configured" }, { status: 503, headers: CORS });
      }
      let lastErr = "state unavailable";
      for (const source of sources) {
        try {
          const bust = (source.includes("?") ? "&" : "?") + "t=" + Date.now();
          const r = await fetch(source + bust, {
            headers: { "user-agent": "otc-bot-worker", "cache-control": "no-cache", "pragma": "no-cache" },
            cf: { cacheTtl: 0, cacheEverything: false },
          });
          const body = await r.text();
          if (r.ok) {
            return new Response(body, {
              status: 200,
              headers: { ...CORS, "content-type": "application/json; charset=utf-8", "cache-control": "no-store" },
            });
          }
          lastErr = `HTTP ${r.status}`;
        } catch (e) {
          lastErr = String(e);
        }
      }
      return Response.json({ running: false, error: lastErr }, { status: 502, headers: CORS });
    }
    if (url.pathname === "/api/export" && request.method === "GET") {
      // Prefer the freshest live backup from the Render backend; fall back to the
      // periodically published backup in GitHub when the backend is restarting.
      const sources = [env.BACKEND_URL ? env.BACKEND_URL + "/api/export" : "", env.BACKUP_URL || ""].filter(Boolean);
      for (const src of sources) {
        try {
          const r = await fetch(src + (src.includes("?") ? "&" : "?") + "t=" + Date.now(), {
            headers: { "user-agent": "otc-bot-worker", "cache-control": "no-cache" },
            cf: { cacheTtl: 0, cacheEverything: false },
          });
          if (r.ok) {
            const body = await r.text();
            const day = new Date().toISOString().slice(0, 10);
            return new Response(body, {
              status: 200,
              headers: {
                ...CORS,
                "content-type": "application/json; charset=utf-8",
                "cache-control": "no-store",
                "content-disposition": `attachment; filename="candlemind-learning-${day}.json"`,
              },
            });
          }
        } catch (_) {
          // try next source
        }
      }
      return Response.json({ ok: false, error: "backup not available yet" }, { status: 502, headers: CORS });
    }
    if ((url.pathname === "/api/export_history" || url.pathname === "/api/export-history") && request.method === "GET") {
      const src = env.BACKEND_URL ? env.BACKEND_URL + "/api/export_history" : "";
      if (!src) return Response.json({ ok: false, error: "BACKEND_URL not configured" }, { status: 503, headers: CORS });
      try {
        const r = await fetch(src + "?t=" + Date.now(), {
          headers: { "user-agent": "otc-bot-worker", "cache-control": "no-cache" },
          cf: { cacheTtl: 0, cacheEverything: false },
        });
        const body = await r.arrayBuffer();
        const day = new Date().toISOString().slice(0, 10);
        return new Response(body, {
          status: r.status,
          headers: {
            ...CORS,
            "content-type": r.headers.get("content-type") || "application/zip",
            "cache-control": "no-store",
            "content-disposition": r.headers.get("content-disposition") || `attachment; filename="candlemind-history-${day}.zip"`,
          },
        });
      } catch (e) {
        return Response.json({ ok: false, error: String(e) }, { status: 502, headers: CORS });
      }
    }
    if ((url.pathname === "/api/analyze" || url.pathname === "/api/candles" || url.pathname === "/api/pairs" || url.pathname === "/api/live") && request.method === "GET") {
      if (!env.BACKEND_URL) {
        return Response.json({ ok: false, error: "BACKEND_URL not configured" }, { status: 503, headers: CORS });
      }
      try {
        const src = env.BACKEND_URL.replace(/\/$/, "") + url.pathname + url.search;
        const r = await fetch(src, {
          headers: { "user-agent": "otc-bot-worker", "cache-control": "no-cache" },
          cf: { cacheTtl: 0, cacheEverything: false },
        });
        const body = await r.text();
        return new Response(body, {
          status: r.status,
          headers: { ...CORS, "content-type": "application/json; charset=utf-8", "cache-control": "no-store" },
        });
      } catch (e) {
        return Response.json({ ok: false, error: String(e) }, { status: 502, headers: CORS });
      }
    }
    if (url.pathname === "/api/import" && request.method === "POST") {
      if (!env.BACKEND_URL) {
        return Response.json({ ok: false, error: "BACKEND_URL not configured" }, { status: 503, headers: CORS });
      }
      try {
        const r = await fetch(env.BACKEND_URL + "/api/import", {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: await request.text(),
        });
        const body = await r.text();
        return new Response(body, {
          status: r.status,
          headers: { ...CORS, "content-type": "application/json; charset=utf-8", "cache-control": "no-store" },
        });
      } catch (e) {
        return Response.json({ ok: false, error: String(e) }, { status: 502, headers: CORS });
      }
    }
    // static dashboard
    return env.ASSETS.fetch(request);
  },
};
