import type { HealthResponse } from './types'

/** 代理到 Java 后端的 /api/health，参数与 Model 检查模式对齐。 */
export async function fetchHealth(
  withScratch = false,
  hr = false,
): Promise<HealthResponse> {
  const params = new URLSearchParams({
    with_scratch: String(withScratch),
    hr: String(hr),
  })

  let res: Response
  try {
    res = await fetch(`/api/health?${params}`)
  } catch {
    throw new Error('network error')
  }

  if (!res.ok) {
    throw new Error(`http ${res.status}`)
  }

  return res.json() as Promise<HealthResponse>
}
