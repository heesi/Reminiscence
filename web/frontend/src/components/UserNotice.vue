<script setup lang="ts">
import type { NoticeTone } from '../utils/messages'

defineProps<{
  tone: NoticeTone
  title: string
  message: string
  actionLabel?: string
}>()

defineEmits<{
  action: []
}>()
</script>

<template>
  <div class="notice" :class="`tone-${tone}`" role="alert">
    <div class="icon" aria-hidden="true">
      <span v-if="tone === 'error'">!</span>
      <span v-else-if="tone === 'warn'">·</span>
      <span v-else>i</span>
    </div>
    <div class="body">
      <p class="title">{{ title }}</p>
      <p class="message">{{ message }}</p>
      <button v-if="actionLabel" type="button" class="action" @click="$emit('action')">
        {{ actionLabel }}
      </button>
    </div>
  </div>
</template>

<style scoped>
.notice {
  display: flex;
  gap: 0.85rem;
  padding: 1rem 1.1rem;
  border-radius: 14px;
  border: 1px solid transparent;
  animation: fade-in 0.35s ease;
}

@keyframes fade-in {
  from {
    opacity: 0;
    transform: translateY(6px);
  }
  to {
    opacity: 1;
    transform: translateY(0);
  }
}

.icon {
  flex-shrink: 0;
  width: 2rem;
  height: 2rem;
  border-radius: 50%;
  display: grid;
  place-items: center;
  font-weight: 700;
  font-size: 0.95rem;
}

.body {
  flex: 1;
  min-width: 0;
}

.title {
  margin: 0;
  font-weight: 600;
  font-size: 0.98rem;
}

.message {
  margin: 0.25rem 0 0;
  color: var(--ink-muted);
  font-size: 0.92rem;
  line-height: 1.55;
}

.action {
  margin-top: 0.65rem;
  padding: 0.4rem 0.85rem;
  border-radius: 999px;
  border: 1px solid var(--border);
  background: var(--bg-card);
  color: var(--ink);
  font-weight: 600;
  font-size: 0.88rem;
  transition: background 0.2s, border-color 0.2s;
}

.action:hover {
  background: #fff;
  border-color: var(--accent-soft);
}

.tone-error {
  background: rgba(155, 34, 38, 0.06);
  border-color: rgba(155, 34, 38, 0.15);
}

.tone-error .icon {
  background: rgba(155, 34, 38, 0.12);
  color: var(--fail);
}

.tone-warn {
  background: rgba(176, 137, 0, 0.07);
  border-color: rgba(176, 137, 0, 0.18);
}

.tone-warn .icon {
  background: rgba(176, 137, 0, 0.14);
  color: var(--warn);
}

.tone-info {
  background: rgba(139, 69, 19, 0.06);
  border-color: rgba(139, 69, 19, 0.12);
}

.tone-info .icon {
  background: rgba(139, 69, 19, 0.1);
  color: var(--accent);
}
</style>
