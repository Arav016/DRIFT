const BASE = "/api";

async function get(path) {
  const res = await fetch(`${BASE}${path}`);
  if (!res.ok) {
    throw new Error(`Request failed (${res.status})`);
  }
  return res.json();
}

export function searchDrugs(query, limit = 10) {
  return get(`/drugs/search?q=${encodeURIComponent(query)}&limit=${limit}`);
}

export function getNeighbors(drugId, { limit = 50, type } = {}) {
  const typeParam = type ? `&type=${encodeURIComponent(type)}` : "";
  return get(`/drugs/${encodeURIComponent(drugId)}/neighbors?limit=${limit}${typeParam}`);
}

export function getProperties(drugId) {
  return get(`/drugs/${encodeURIComponent(drugId)}/properties`);
}
