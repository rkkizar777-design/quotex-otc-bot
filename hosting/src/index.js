const DASH_HEADERS = {
  "content-type": "text/html; charset=utf-8",
  "cache-control": "no-store",
};

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname === "/health") {
      return Response.json({ ok: true, service: "otc-bot", ts: Date.now() });
    }
    if (url.pathname === "/api/state") {
      const source = env.STATE_URL;
      if (!source) {
        return Response.json({ running: false, error: "STATE_URL not configured" }, { status: 503 });
      }
      try {
        const bust = (source.includes("?") ? "&" : "?") + "t=" + Date.now();
        const r = await fetch(source + bust, {
          headers: { "user-agent": "otc-bot-worker", "cache-control": "no-cache", "pragma": "no-cache" },
          cf: { cacheTtl: 0, cacheEverything: false },
        });
        const body = await r.text();
        return new Response(body, {
          status: r.status,
          headers: {
            "content-type": "application/json; charset=utf-8",
            "cache-control": "no-store",
            "access-control-allow-origin": "*",
          },
        });
      } catch (e) {
        return Response.json({ running: false, error: String(e) }, { status: 502 });
      }
    }
    // static dashboard
    return env.ASSETS.fetch(request);
  },
};
