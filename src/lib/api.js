const API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000'
export const DEFAULT_MAX_UPLOAD_BYTES = 100 * 1024 * 1024

export function formatUploadLimit(bytes) {
  const megabytes = Math.floor(bytes / (1024 * 1024))
  return `${megabytes} MB`
}

async function request(path, options = {}) {
  let response
  try {
    response = await fetch(`${API_BASE}${path}`, options)
  } catch {
    throw new Error('Cannot reach the API. Start the FastAPI server, then try again.')
  }

  const body = await response.json().catch(() => ({}))
  if (!response.ok) {
    const detail = typeof body.detail === 'string' ? body.detail : 'The request could not be completed.'
    throw new Error(detail)
  }
  return body
}

export function uploadCsv(file, maxUploadBytes = DEFAULT_MAX_UPLOAD_BYTES) {
  if (file.size > maxUploadBytes) {
    throw new Error(`The selected CSV is too large. The maximum upload size is ${formatUploadLimit(maxUploadBytes)} (${maxUploadBytes.toLocaleString()} bytes).`)
  }
  const form = new FormData()
  form.append('file', file)
  return request('/api/datasets', { method: 'POST', body: form })
}

export function trainModels(payload) {
  return request('/api/train', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
}

export function predict(datasetId, payload) {
  return request(`/api/datasets/${datasetId}/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
}

export function deleteDataset(datasetId) {
  return request(`/api/datasets/${datasetId}`, { method: 'DELETE' })
}

export function getHealth() {
  return request('/api/health')
}
