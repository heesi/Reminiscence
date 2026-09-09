<script setup lang="ts">
</script>

<template>
  <div class="progress-overlay">
    <div class="progress-card">
      <div class="pulse-ring" aria-hidden="true">
        <span class="ring" />
        <span class="core" />
      </div>
      <p class="title">正在修复您的老照片</p>
      <p class="sub">请保持页面打开，这可能需要一两分钟</p>
    </div>
  </div>
</template>

<style scoped>
.progress-overlay {
  position: absolute;
  inset: 0;
  z-index: 5;
  display: grid;
  place-items: center;
  background: rgba(20, 17, 14, 0.6);
  backdrop-filter: blur(4px);
}

.progress-card {
  text-align: center;
  color: #fff;
  padding: 1rem;
}

.pulse-ring {
  position: relative;
  width: 3rem;
  height: 3rem;
  margin: 0 auto 0.85rem;
}

.ring {
  position: absolute;
  inset: 0;
  border-radius: 50%;
  border: 2px solid rgba(255, 255, 255, 0.45);
  animation: pulse 1.8s ease-out infinite;
}

.core {
  position: absolute;
  inset: 0.65rem;
  border-radius: 50%;
  background: linear-gradient(145deg, var(--accent-soft), var(--accent));
}

@keyframes pulse {
  0% {
    transform: scale(0.92);
    opacity: 0.9;
  }
  70% {
    transform: scale(1.08);
    opacity: 0.35;
  }
  100% {
    transform: scale(0.92);
    opacity: 0.9;
  }
}

.title {
  margin: 0;
  font-family: 'Noto Serif SC', serif;
  font-size: 1.1rem;
  font-weight: 600;
}

.sub {
  margin: 0.4rem 0 0;
  font-size: 0.88rem;
  opacity: 0.88;
}
</style>
