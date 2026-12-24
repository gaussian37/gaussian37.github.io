(function () {
  var nav = document.getElementById('navbarSupportedContent');
  var toggle = document.getElementById('menu-toggle');
  if (!nav || !toggle) return;
  var dropdowns = Array.prototype.slice.call(nav.querySelectorAll('.dropdown-toggle'));

  function setDropdown(button, open) {
    button.setAttribute('aria-expanded', String(open));
    document.getElementById(button.getAttribute('aria-controls')).classList.toggle('show', open);
  }

  function closeDropdowns(except) {
    dropdowns.forEach(function (button) {
      if (button !== except) setDropdown(button, false);
    });
  }

  function setMenu(open) {
    nav.classList.toggle('show', open);
    toggle.setAttribute('aria-expanded', String(open));
    toggle.setAttribute('aria-label', open ? '메뉴 닫기' : '메뉴 열기');
    if (!open) closeDropdowns();
  }

  toggle.addEventListener('click', function () {
    setMenu(!nav.classList.contains('show'));
  });

  dropdowns.forEach(function (button) {
    button.addEventListener('click', function () {
      closeDropdowns(button);
      setDropdown(button, button.getAttribute('aria-expanded') !== 'true');
    });
  });

  document.addEventListener('click', function (event) {
    if (!event.target.closest('.category-box .navbar')) setMenu(false);
  });

  document.addEventListener('keydown', function (event) {
    if (event.key !== 'Escape') return;
    var opened = dropdowns.filter(function (button) {
      return button.getAttribute('aria-expanded') === 'true';
    })[0];
    if (opened) {
      closeDropdowns();
      opened.focus();
    } else if (nav.classList.contains('show')) {
      setMenu(false);
      toggle.focus();
    }
  });
})();
