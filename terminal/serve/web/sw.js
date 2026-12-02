// IKISUGI PWA Service Worker: offline static shell + Web Push background notifications
const CACHE_NAME = "ikisugi-shell-v1";
const STATIC_PREFIXES = ["/web/", "/fonts/"];
const STATIC_EXACT = new Set(["/icon-192.png", "/icon-512.png", "/favicon.svg", "/favicon.ico"]);

self.addEventListener("install", () => {
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    ).then(() => self.clients.claim())
  );
});

function isStaticShellRequest(req) {
  if (req.method !== "GET") return false;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return false;
  if (STATIC_EXACT.has(url.pathname)) return true;
  return STATIC_PREFIXES.some((p) => url.pathname.startsWith(p));
}

self.addEventListener("fetch", (event) => {
  if (!isStaticShellRequest(event.request)) return;
  event.respondWith(
    fetch(event.request)
      .then((resp) => {
        if (resp && resp.ok && resp.type === "basic") {
          const copy = resp.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(event.request, copy)).catch(() => {});
        }
        return resp;
      })
      .catch(() => caches.match(event.request))
  );
});

self.addEventListener("push", (event) => {
  let data = {
    title: "IKISUGI",
    body: "Background inference update",
    url: "/",
    tag: "ikisugi",
    jobId: "",
  };
  if (event.data) {
    try {
      data = Object.assign(data, event.data.json());
    } catch (e) {
      data.body = event.data.text();
    }
  }
  event.waitUntil(
    self.registration.showNotification(data.title, {
      body: data.body,
      icon: "/icon-192.png",
      badge: "/icon-192.png",
      tag: data.tag || "ikisugi",
      renotify: true,
      data: { url: data.url || "/", jobId: data.jobId || "" },
    })
  );
});

self.addEventListener("notificationclick", (event) => {
  event.notification.close();
  const noteData = event.notification.data || {};
  const targetUrl = noteData.url || "/";
  const jobId = noteData.jobId || "";
  event.waitUntil(
    self.clients.matchAll({ type: "window", includeUncontrolled: true }).then((list) => {
      for (const client of list) {
        if ("focus" in client) {
          client.focus();
          if (jobId && client.postMessage) {
            client.postMessage({ type: "ikisugi-open-job", jobId });
          }
          return;
        }
      }
      if (self.clients.openWindow) return self.clients.openWindow(targetUrl);
    })
  );
});
