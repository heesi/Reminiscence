export interface RestoreResponse {
  job_id: string
  success: boolean
  original_url: string | null
  restored_url: string | null
  error_message: string | null
}

export interface HealthResponse {
  status: 'ok' | 'degraded' | 'fail'
  backend: string
  model: {
    status: string
    reachable: boolean
    version: string | null
    cuda_available: boolean
    cuda_device_count: number
    dlib_predictor_exists: boolean
    checkpoint_root: string | null
    missing_checkpoints: Array<{
      path: string
      exists: boolean
      description: string
    }>
    error_message: string | null
  }
}

export type AppPhase = 'idle' | 'restoring' | 'done' | 'error'

export interface RestoreResult {
  jobId: string
  originalUrl: string
  restoredUrl: string
}
