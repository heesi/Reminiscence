<script setup lang="ts">
/** 挂载时拉 /api/health；label · hint 合并为一行 pill，供 App 在修复后 reload。 */
import { computed, onMounted, ref } from 'vue'
import { fetchHealth } from '../api/health'
import type { HealthResponse } from '../api/types'
import { serviceStatusLabel } from '../utils/messages'

const health = ref<HealthResponse | null>(null)
const loading = ref(true)
const offline = ref(false)

const viewStatus = computed(() => {
  if (loading.value) return serviceStatusLabel('loading')
  if (offline.value) return serviceStatusLabel('offline')
  const s = health.value?.status ?? 'fail'
  if (s === 'ok') return serviceStatusLabel('ok')
  if (s === 'degraded') return serviceStatusLabel('degraded')
  return serviceStatusLabel('fail')
})

const statusLine = computed(() => {
  const { label, hint } = viewStatus.value
  if (hint) {
    return `${label} · ${hint}`
  }
  return label
})

async function loadHealth() {
  loading.value = true
  offline.value = false
  try {
    health.value = await fetchHealth()
  } catch {
    offline.value = true
    health.value = null
  } finally {
    loading.value = false
  }
}

onMounted(loadHealth)

defineExpose({ reload: loadHealth })
</script>

<template>
  <div v-if="!loading" class="service-status" :class="`tone-${viewStatus.tone}`">
    <span class="dot" aria-hidden="true" />
    <span class="text">{{ statusLine }}</span>
  </div>
</template>

<style scoped>
.service-status {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  margin-top: 0.5rem;
  padding: 0.32rem 0.85rem;
  border-radius: 999px;
  font-size: 0.8rem;
  font-weight: 500;
  border: 1px solid var(--border);
  background: rgba(255, 252, 248, 0.85);
  backdrop-filter: blur(4px);
  max-width: 100%;
  white-space: nowrap;
}

.dot {
  flex-shrink: 0;
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: currentColor;
}

.text {
  overflow: hidden;
  text-overflow: ellipsis;
}

.tone-ok {
  color: var(--ok);
}

.tone-warn {
  color: var(--warn);
}

.tone-fail {
  color: var(--fail);
}

.tone-muted {
  color: var(--ink-muted);
}

@media (max-width: 640px) {
  .service-status {
    white-space: normal;
    text-align: left;
    border-radius: 12px;
  }
}
</style>
