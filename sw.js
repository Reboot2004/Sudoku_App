// Offline resilience for OTA app bundles.
// Caches the newest remote manifest + JS/CSS so an offline launch can still
// run the latest version instead of falling back to the old bundled APK code.
const CACHE = 'dc-app-v1';
const REMOTE = /^https:\/\/(reboot2004\.github\.io|cdn\.jsdelivr\.net|raw\.githubusercontent\.com)\//;

self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', event => event.waitUntil(self.clients.claim()));

function cleanUrl(raw) {
  const u = new URL(raw, self.location.href);
  u.search = '';
  u.hash = '';
  return u.toString();
}

self.addEventListener('fetch', event => {
  const req = event.request;
  if (req.method !== 'GET') return;
  const key = cleanUrl(req.url);
  const isRemote = REMOTE.test(key);
  const isLocal = key.startsWith(self.location.origin + '/');
  if (!isRemote && !isLocal) return;

  const isData = /app-manifest\.json|app-config\.json|\/data\/today\.json/.test(key);
  event.respondWith(
    isData
      ? fetch(req)
          .then(res => {
            const copy = res.clone();
            caches.open(CACHE).then(c => c.put(key, copy));
            return res;
          })
          .catch(async () => (await caches.match(key)) || Response.error())
      : caches.match(key).then(hit => hit || fetch(req).then(res => {
          const copy = res.clone();
          caches.open(CACHE).then(c => c.put(key, copy));
          return res;
        }))
  );
});
