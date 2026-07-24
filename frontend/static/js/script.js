document.addEventListener('DOMContentLoaded', () => {
  // 1. Mobile Hamburger Menu Toggle
  const toggleBtn = document.getElementById('mobile-menu-toggle');
  const topNav = document.getElementById('top-nav');

  if (toggleBtn && topNav) {
    toggleBtn.addEventListener('click', () => {
      topNav.classList.toggle('is-active');
    });

    // Close mobile nav when clicking a link inside
    topNav.querySelectorAll('.nav-item').forEach(item => {
      item.addEventListener('click', () => {
        topNav.classList.remove('is-active');
      });
    });
  }

  // 2. Active Link Highlighting based on current URL path
  const currentPath = window.location.pathname.toLowerCase();
  const navItems = document.querySelectorAll('.top-nav .nav-item');

  navItems.forEach(item => {
    const href = item.getAttribute('href');
    if (!href) return;
    
    const linkPath = href.split('#')[0].toLowerCase();
    item.classList.remove('active');

    if (currentPath === linkPath || (currentPath === '/' && linkPath === '/predict')) {
      item.classList.add('active');
    }
  });

  // 3. Toast Notification Helper
  window.showToast = function(message, type = 'info') {
    let container = document.getElementById('toast-container');
    if (!container) {
      container = document.createElement('div');
      container.id = 'toast-container';
      container.className = 'toast-container';
      document.body.appendChild(container);
    }

    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;
    const icon = type === 'success' ? '✓' : (type === 'error' ? '⚠️' : 'ℹ️');
    toast.innerHTML = `<span>${icon}</span> <span>${message}</span>`;
    container.appendChild(toast);

    setTimeout(() => {
      toast.style.opacity = '0';
      toast.style.transform = 'translateX(50px)';
      setTimeout(() => toast.remove(), 350);
    }, 4000);
  };

  // 4. Trigger Toasts from URL Query Params
  const urlParams = new URLSearchParams(window.location.search);
  if (urlParams.get('upload_success') === 'true') {
    showToast('Dataset uploaded successfully!', 'success');
  }
  if (urlParams.get('train_success') === 'true') {
    showToast('Model trained successfully!', 'success');
  }
  if (urlParams.get('error_msg')) {
    showToast(urlParams.get('error_msg'), 'error');
  }

  // 5. Drag and Drop File Upload Enhancement
  const dropZones = document.querySelectorAll('.file-drop-zone');
  dropZones.forEach(zone => {
    const fileInput = zone.querySelector('input[type="file"]');
    if (!fileInput) return;

    ['dragenter', 'dragover'].forEach(eventName => {
      zone.addEventListener(eventName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        zone.classList.add('drag-over');
      }, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
      zone.addEventListener(eventName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        zone.classList.remove('drag-over');
      }, false);
    });

    zone.addEventListener('drop', (e) => {
      const dt = e.dataTransfer;
      const files = dt.files;
      if (files && files.length > 0) {
        fileInput.files = files;
        fileInput.dispatchEvent(new Event('change'));
      }
    });
  });

  // 6. Prevent Form Double-Submits & Show Context Loading Overlays
  document.querySelectorAll('form').forEach(form => {
    form.addEventListener('submit', function() {
      const submitBtn = this.querySelector('button[type="submit"]');
      if (submitBtn) {
        submitBtn.disabled = true;
      }
    });
  });
});
