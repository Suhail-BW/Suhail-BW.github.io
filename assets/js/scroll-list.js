// Show the first 5 items of each .scroll-list; the rest are reached by scrolling.
(function () {
  const VISIBLE = 5;
  const lists = document.querySelectorAll('.scroll-list');

  function fit() {
    lists.forEach((box) => {
      const items = box.querySelectorAll('li');
      if (items.length <= VISIBLE) return;
      box.classList.add('is-scrollable');
      box.tabIndex = 0; // lets keyboard users scroll
      const height = items[VISIBLE - 1].getBoundingClientRect().bottom - items[0].getBoundingClientRect().top;
      box.style.maxHeight = Math.ceil(height) + 'px';
    });
  }

  fit();
  window.addEventListener('resize', fit);
  if (document.fonts) document.fonts.ready.then(fit);
})();
