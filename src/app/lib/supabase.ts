import { createClient } from '@supabase/supabase-js';
import { projectId, publicAnonKey } from '../../../utils/supabase/info';

const supabaseUrl =
  import.meta.env.VITE_SUPABASE_URL || `https://${projectId}.supabase.co`;
const supabaseAnonKey =
  import.meta.env.VITE_SUPABASE_ANON_KEY || publicAnonKey;

export const supabase = createClient(supabaseUrl, supabaseAnonKey);

export const serverUrl = `${supabaseUrl}/functions/v1/make-server-267f669b`;

async function request<T>(
  endpoint: string,
  accessToken: string | undefined,
  options: RequestInit = {}
): Promise<T> {
  const response = await fetch(`${serverUrl}${endpoint}`, {
    ...options,
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${accessToken || supabaseAnonKey}`,
      ...options.headers,
    },
  });

  if (!response.ok) {
    const error = await response
      .json()
      .catch(() => ({ error: `HTTP ${response.status}` }));
    throw new Error(error.error || `HTTP ${response.status}`);
  }

  return response.json() as Promise<T>;
}

export const api = {
  signout: async (accessToken: string): Promise<{ success: boolean }> => {
    return request('/auth/signout', accessToken, {
      method: 'POST',
    });
  },

  updatePoints: async (
    accessToken: string,
    points: number,
    reason?: string
  ): Promise<{ points: number }> => {
    return request('/farmer/points', accessToken, {
      method: 'POST',
      body: JSON.stringify({ points, reason }),
    });
  },
};
