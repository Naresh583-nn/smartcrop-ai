/**
 * SmartCrop AI - Frontend Client Architecture & Interactions
 * Supports multilingual instantaneous DOM replacement, mobile drawer sheet,
 * features carousel, form validation, speech STT/TTS, and state persistence.
 */

const SmartCrop = {
  currentLang: localStorage.getItem('smartcrop_lang') || 'en',
  isMuted: localStorage.getItem('smartcrop_muted') === 'true',
  i18nCache: {},
  hasAppliedNonEnglish: false,
  clientMemoryCache: {},

  async init() {
    this.initTheme();
    this.initActiveNav();
    this.initMobileMenu();
    this.initCarousel();
    await this.initLanguageSwitcher();
    this.initExportButtons();
    this.initCopyButtons();
  },

  // 0. Dark / Light Theme Switching
  initTheme() {
    const savedTheme = localStorage.getItem('smartcrop_theme') || 
      (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
    document.documentElement.setAttribute('data-theme', savedTheme);
    this.updateThemeIcon(savedTheme);

    const toggleBtn = document.getElementById('themeToggleBtn');
    if (toggleBtn) {
      toggleBtn.addEventListener('click', () => {
        const current = document.documentElement.getAttribute('data-theme') || 'light';
        const next = current === 'dark' ? 'light' : 'dark';
        document.documentElement.setAttribute('data-theme', next);
        localStorage.setItem('smartcrop_theme', next);
        this.updateThemeIcon(next);
        const msg = next === 'dark'
          ? this.t('toast_theme_dark', 'Switched to Dark Mode')
          : this.t('toast_theme_light', 'Switched to Light Mode');
        this.showToast(msg, 'info');
      });
    }
  },

  updateThemeIcon(theme) {
    const icon = document.getElementById('themeIcon');
    if (!icon) return;
    if (theme === 'dark') {
      icon.className = 'fa-solid fa-sun';
      icon.style.color = '#F4A261';
    } else {
      icon.className = 'fa-solid fa-moon';
      icon.style.color = 'var(--text-primary)';
    }
  },

  // Toast Notification System
  showToast(message, type = 'success') {
    const container = document.getElementById('toastContainer');
    if (!container) return;

    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    const iconMap = {
      success: 'fa-circle-check',
      error: 'fa-circle-exclamation',
      info: 'fa-circle-info'
    };
    const iconClass = iconMap[type] || 'fa-bell';
    toast.innerHTML = `<i class="fa-solid ${iconClass}"></i><span>${message}</span>`;
    container.appendChild(toast);

    setTimeout(() => {
      if (toast.parentNode) toast.parentNode.removeChild(toast);
    }, 4000);
  },

  // Copy to Clipboard Utility
  async copyText(text, label = "Content") {
    try {
      await navigator.clipboard.writeText(text);
      this.showToast(this.t('toast_copied', `${label} copied to clipboard!`), 'success');
    } catch (err) {
      this.showToast(this.t('toast_copy_failed', 'Failed to copy to clipboard'), 'error');
    }
  },

  initCopyButtons() {
    document.querySelectorAll('[data-copy-target]').forEach(btn => {
      btn.addEventListener('click', () => {
        const targetId = btn.getAttribute('data-copy-target');
        const targetEl = document.getElementById(targetId);
        if (targetEl) {
          this.copyText(targetEl.innerText, "Advisory");
        }
      });
    });
  },

  // 1. Navigation Active Link State (UTC-23)
  initActiveNav() {
    const path = window.location.pathname;
    const desktopLinks = document.querySelectorAll('.nav-link');
    const mobileLinks = document.querySelectorAll('.mobile-nav-link');

    desktopLinks.forEach(link => {
      const href = link.getAttribute('href');
      if (href === path || (path === '/' && href === '/') || (href !== '/' && path.startsWith(href))) {
        link.classList.add('active');
      } else {
        link.classList.remove('active');
      }
    });

    mobileLinks.forEach(link => {
      const href = link.getAttribute('href');
      if (href === path || (path === '/' && href === '/') || (href !== '/' && path.startsWith(href))) {
        link.classList.add('active');
      } else {
        link.classList.remove('active');
      }
    });
  },

  // 2. Mobile Hamburger Side-Sheet (<768px) (UTC-17)
  initMobileMenu() {
    const hamburgerBtn = document.getElementById('hamburgerBtn');
    const sideSheet = document.getElementById('mobileSideSheet');
    const scrim = document.getElementById('mobileScrim');
    const closeBtn = document.getElementById('closeSheetBtn');

    if (hamburgerBtn && sideSheet && scrim) {
      hamburgerBtn.addEventListener('click', () => {
        sideSheet.classList.add('open');
        scrim.classList.add('open');
        document.body.style.overflow = 'hidden';
      });

      const closeMenu = () => {
        sideSheet.classList.remove('open');
        scrim.classList.remove('open');
        document.body.style.overflow = '';
      };

      if (closeBtn) closeBtn.addEventListener('click', closeMenu);
      scrim.addEventListener('click', closeMenu);
      sideSheet.querySelectorAll('.mobile-nav-link').forEach(link => {
        link.addEventListener('click', closeMenu);
      });
      document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && sideSheet.classList.contains('open')) {
          closeMenu();
        }
      });
    }
  },

  // 3. Homepage Features Carousel (UTC-16)
  initCarousel() {
    const track = document.getElementById('carouselTrack');
    const prevBtn = document.getElementById('carouselPrev');
    const nextBtn = document.getElementById('carouselNext');

    if (!track || !prevBtn || !nextBtn) return;

    let currentIndex = 0;
    const cards = track.querySelectorAll('.carousel-card');
    const totalCards = cards.length;

    const getVisibleCards = () => {
      if (window.innerWidth <= 640) return 1;
      if (window.innerWidth <= 1024) return 2;
      return 3;
    };

    const updateCarousel = () => {
      const visible = getVisibleCards();
      const maxIndex = Math.max(0, totalCards - visible);
      currentIndex = Math.min(Math.max(0, currentIndex), maxIndex);

      const gap = parseFloat(window.getComputedStyle(track).gap) || 20;
      const cardWidth = cards.length ? cards[0].getBoundingClientRect().width : 0;
      const offsetPx = cardWidth > 0 ? currentIndex * (cardWidth + gap) : 0;
      track.style.transform = `translateX(-${offsetPx}px)`;

      prevBtn.disabled = (currentIndex === 0);
      nextBtn.disabled = (currentIndex >= maxIndex);
    };

    nextBtn.addEventListener('click', () => {
      currentIndex++;
      updateCarousel();
    });

    prevBtn.addEventListener('click', () => {
      currentIndex--;
      updateCarousel();
    });

    window.addEventListener('resize', updateCarousel);
    updateCarousel();
  },

  // 4. Instant Multilingual UI Translation (UTC-12)
  async initLanguageSwitcher() {
    const selector = document.getElementById('languageSelect');
    if (selector) {
      selector.value = this.currentLang;
      selector.addEventListener('change', async (e) => {
        const newLang = e.target.value;
        await this.setLanguage(newLang);
      });
    }
    await this.applyTranslations(this.currentLang);
  },

  async setLanguage(lang) {
    this.currentLang = lang;
    localStorage.setItem('smartcrop_lang', lang);
    await this.applyTranslations(lang);
  },

  t(key, fallback = '') {
    const dict = this.i18nCache[this.currentLang] || this.i18nCache['en'] || {};
    return dict[key] || fallback || key;
  },

  async applyTranslations(lang) {
    // Templates are pre-rendered in English; skip redundant initial fetch/DOM rewrite
    if (lang === 'en' && !this.hasAppliedNonEnglish) {
      document.documentElement.setAttribute('lang', 'en');
      return;
    }
    if (lang !== 'en') {
      this.hasAppliedNonEnglish = true;
    }

    const storageKey = `smartcrop_i18n_v20261208c_${lang}`;
    if (!this.i18nCache[lang]) {
      try {
        const cached = localStorage.getItem(storageKey);
        if (cached) {
          this.i18nCache[lang] = JSON.parse(cached);
        }
      } catch (e) {}
    }

    if (!this.i18nCache[lang]) {
      try {
        const res = await fetch(`/api/i18n/${lang}`);
        if (res.ok) {
          this.i18nCache[lang] = await res.json();
          try {
            localStorage.setItem(storageKey, JSON.stringify(this.i18nCache[lang]));
          } catch (e) {}
        }
      } catch (err) {
        console.error("Failed to load strings for:", lang, err);
      }
    }

    document.documentElement.setAttribute('lang', lang);
    const dict = this.i18nCache[lang] || {};

    document.querySelectorAll('[data-i18n]').forEach(el => {
      const key = el.getAttribute('data-i18n');
      if (!dict[key]) return;
      if (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA') {
        el.placeholder = dict[key];
      } else if (el.children.length === 0) {
        el.textContent = dict[key];
      } else {
        // Preserve child icons/elements by updating only direct text nodes
        let updated = false;
        el.childNodes.forEach(node => {
          if (node.nodeType === Node.TEXT_NODE && node.textContent.trim().length > 0) {
            const leading = node.textContent.match(/^\s*/)[0];
            const trailing = node.textContent.match(/\s*$/)[0];
            node.textContent = `${leading}${dict[key]}${trailing}`;
            updated = true;
          }
        });
        if (!updated) {
          el.appendChild(document.createTextNode(` ${dict[key]}`));
        }
      }
    });

    document.querySelectorAll('[data-i18n-placeholder]').forEach(el => {
      const key = el.getAttribute('data-i18n-placeholder');
      if (dict[key]) el.placeholder = dict[key];
    });

    document.querySelectorAll('[data-i18n-title]').forEach(el => {
      const key = el.getAttribute('data-i18n-title');
      if (dict[key]) el.title = dict[key];
    });

    document.querySelectorAll('[data-i18n-aria-label]').forEach(el => {
      const key = el.getAttribute('data-i18n-aria-label');
      if (dict[key]) el.setAttribute('aria-label', dict[key]);
    });

    window.dispatchEvent(new CustomEvent('smartcrop:languageChanged', { detail: { lang, dict } }));
  },

  // 5. Form Persistence & Default Data (UTC-24, UTC-25)
  initFormPersistence(formId, defaultData = {}, storageKey = null) {
    const form = document.getElementById(formId);
    if (!form) return;

    const key = storageKey || `smartcrop_form_${formId}`;
    const resultCard = document.getElementById('resultCard');

    // 1. Check if saved data exists; if not, apply default sample data
    let saved = null;
    try {
      saved = JSON.parse(localStorage.getItem(key));
    } catch (e) {}

    const dataToApply = saved || defaultData;
    Object.keys(dataToApply).forEach(name => {
      const input = form.elements[name];
      if (input && dataToApply[name] !== undefined) {
        input.value = dataToApply[name];
      }
    });

    // Save on input
    form.addEventListener('input', () => {
      const currentData = {};
      Array.from(form.elements).forEach(el => {
        if (el.name) currentData[el.name] = el.value;
      });
      localStorage.setItem(key, JSON.stringify(currentData));
    });

    // 2. AI Result Persistence (UTC-25)
    if (resultCard) {
      const savedResult = localStorage.getItem(`${key}_result`);
      if (savedResult) {
        try {
          const resObj = JSON.parse(savedResult);
          if (typeof renderResult === 'function') {
            renderResult(resObj);
            resultCard.classList.add('visible');
          }
        } catch (e) {}
      }
    }
  },

  saveResultState(storageKey, resultData) {
    localStorage.setItem(`${storageKey}_result`, JSON.stringify(resultData));
    if (this.showToast) {
      this.showToast(this.t('toast_advisory_saved', "Advisory generated and saved successfully!"), "success");
    }
  },

  // 6. Form Input Validation (e.g. Nitrogen >= 0) (UTC-14)
  validateNonNegative(input, errorElementId, message = null) {
    const errorEl = document.getElementById(errorElementId);
    const val = parseFloat(input.value);

    if (isNaN(val) || val < 0) {
      input.classList.add('is-invalid');
      if (errorEl) {
        const i18nKey = errorEl.getAttribute('data-i18n');
        errorEl.textContent = (i18nKey ? this.t(i18nKey) : null) || message || this.t('error_non_negative', "Value must be non-negative (>= 0).");
        errorEl.classList.add('visible');
      }
      return false;
    } else {
      input.classList.remove('is-invalid');
      if (errorEl) {
        errorEl.classList.remove('visible');
      }
      return true;
    }
  },

  // 7. Image Upload & Validation (UTC-19)
  setupImageUpload(inputId, previewId, dropzoneId, submitBtnId, errorElId) {
    const fileInput = document.getElementById(inputId);
    const previewContainer = document.getElementById(previewId);
    const dropzone = document.getElementById(dropzoneId);
    const submitBtn = document.getElementById(submitBtnId);
    const errorEl = document.getElementById(errorElId);

    if (!fileInput) return;

    const allowedTypes = ['image/jpeg', 'image/png', 'image/webp', 'image/jpg', 'image/pjpeg', 'image/x-png'];
    const allowedExtRe = /\.(jpe?g|png|webp|jfif|bmp)$/i;

    const handleFile = (file) => {
      if (!file) return;

      const mimeOk = file.type && allowedTypes.includes(file.type.toLowerCase());
      const extOk = file.name && allowedExtRe.test(file.name);
      if (!mimeOk && !extOk) {
        if (errorEl) {
          errorEl.textContent = this.t('error_invalid_file', "Invalid file type. Only JPG, PNG, and WEBP images are accepted.");
          errorEl.classList.add('visible');
        }
        if (submitBtn) submitBtn.disabled = true;
        if (previewContainer) previewContainer.style.display = 'none';
        fileInput.value = "";
        return false;
      }

      if (errorEl) errorEl.classList.remove('visible');
      if (submitBtn) submitBtn.disabled = false;

      // Show preview
      const reader = new FileReader();
      reader.onload = (e) => {
        if (previewContainer) {
          const img = previewContainer.querySelector('img') || document.createElement('img');
          img.src = e.target.result;
          previewContainer.innerHTML = '';
          previewContainer.appendChild(img);
          previewContainer.style.display = 'block';
        }
      };
      reader.readAsDataURL(file);
      return true;
    };

    fileInput.addEventListener('change', (e) => {
      if (e.target.files && e.target.files[0]) {
        handleFile(e.target.files[0]);
      }
    });

    if (dropzone) {
      dropzone.addEventListener('click', () => fileInput.click());
      dropzone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropzone.style.borderColor = '#E6AF2E';
      });
      dropzone.addEventListener('dragleave', () => {
        dropzone.style.borderColor = 'var(--primary-color)';
      });
      dropzone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropzone.style.borderColor = 'var(--primary-color)';
        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
          fileInput.files = e.dataTransfer.files;
          handleFile(e.dataTransfer.files[0]);
        }
      });
    }
  },

  // 8. Data Export Empty State & Download (UTC-15, UTC-20)
  async initExportButtons() {
    const chatBtn = document.getElementById('exportChatBtn');
    const featuresBtn = document.getElementById('exportFeaturesBtn');
    const emptyNotice = document.getElementById('emptyExportNotice');

    if (!chatBtn || !featuresBtn) return;

    try {
      const res = await fetch('/api/export/counts');
      if (res.ok) {
        const counts = await res.json();
        const hasChat = counts.chat_count > 0;
        const hasFeatures = counts.feature_count > 0;

        chatBtn.disabled = !hasChat;
        featuresBtn.disabled = !hasFeatures;

        if (!hasChat && !hasFeatures && emptyNotice) {
          emptyNotice.style.display = 'block';
        } else if (emptyNotice) {
          emptyNotice.style.display = 'none';
        }
      }
    } catch (e) {
      chatBtn.disabled = true;
      featuresBtn.disabled = true;
    }

    chatBtn.addEventListener('click', () => {
      window.location.href = '/api/export/chat';
    });

    featuresBtn.addEventListener('click', () => {
      window.location.href = '/api/export/features';
    });
  }
};

document.addEventListener('DOMContentLoaded', () => {
  SmartCrop.init();
});
