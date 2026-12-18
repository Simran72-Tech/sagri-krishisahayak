export const BACKEND_API_BASE_URL = (
  import.meta.env.VITE_BACKEND_API_URL || 'http://127.0.0.1:8000'
).replace(/\/+$/, '');

export async function requestBackendJson<T = any>(
  path: string,
  options: RequestInit = {}
): Promise<T> {
  const normalizedPath = path.startsWith('/') ? path : `/${path}`;
  const response = await fetch(`${BACKEND_API_BASE_URL}${normalizedPath}`, {
    ...options,
    headers: {
      'Content-Type': 'application/json',
      ...options.headers,
    },
  });

  if (!response.ok) {
    let message = `Request failed with status ${response.status}`;
    try {
      const errorData = await response.json();
      if (errorData?.detail) {
        message =
          typeof errorData.detail === 'string'
            ? errorData.detail
            : JSON.stringify(errorData.detail);
      } else if (errorData?.error) {
        message = String(errorData.error);
      }
    } catch {
      // Keep default HTTP status message if body is not JSON
    }
    throw new Error(message);
  }

  return response.json() as Promise<T>;
}

export async function postBackendJson<T = any>(
  path: string,
  body: unknown,
  accessToken?: string
): Promise<T> {
  return requestBackendJson<T>(path, {
    method: 'POST',
    headers: accessToken ? { Authorization: `Bearer ${accessToken}` } : undefined,
    body: JSON.stringify(body),
  });
}

export async function getBackendJson<T = any>(
  path: string,
  accessToken?: string
): Promise<T> {
  return requestBackendJson<T>(path, {
    method: 'GET',
    headers: accessToken ? { Authorization: `Bearer ${accessToken}` } : undefined,
  });
}
