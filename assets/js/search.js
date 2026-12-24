(function () {
  var PAGE_SIZE = 20;
  var dialog = document.getElementById('search-dialog');
  var openButton = document.getElementById('search-open');
  if (!dialog || !openButton) return;
  if (typeof dialog.showModal !== 'function') {
    openButton.hidden = true;
    return;
  }

  var input = document.getElementById('search-input');
  var filters = document.getElementById('search-filters');
  var status = document.getElementById('search-status');
  var list = document.getElementById('search-results');
  var more = document.getElementById('search-more');

  var posts = null;
  var titlesState = 'idle';   // idle, loading, ready, failed
  var contentState = 'idle';
  var section = '';
  var limit = PAGE_SIZE;
  var searched = '';
  var timer;

  // 메뉴에 있는 카테고리 이름을 필터 이름으로 사용
  var sectionNames = {};
  document.querySelectorAll('[data-section]').forEach(function (button) {
    sectionNames[button.getAttribute('data-section')] = button.textContent.trim();
  });

  function sectionOf(category) {
    var id = String(category || '').split('-')[0].toLowerCase();
    return sectionNames[id] ? id : 'etc';
  }

  function compact(text) {
    return text.replace(/[\s_-]+/g, '');
  }

  // strip_html 뒤에 남은 HTML 엔티티를 글자로 되돌림
  var ENTITIES = { lt: '<', gt: '>', quot: '"', '#39': "'", nbsp: ' ', amp: '&' };
  function decode(text) {
    return text.replace(/&(lt|gt|quot|#39|nbsp|amp);/g, function (_, name) { return ENTITIES[name]; });
  }

  function getJson(url) {
    return fetch(url).then(function (response) {
      if (!response.ok) throw new Error('HTTP ' + response.status);
      return response.json();
    });
  }

  function loadTitles() {
    if (titlesState === 'loading' || titlesState === 'ready') return;
    titlesState = 'loading';
    getJson(dialog.dataset.titles).then(function (items) {
      posts = items.map(function (item) {
        var title = item.t || '';
        var tags = (item.g || []).join(', ');
        return {
          url: item.u, title: title, date: item.d, section: sectionOf(item.c),
          titleKey: title.toLowerCase(), titleCompact: compact(title.toLowerCase()),
          tagKey: tags.toLowerCase(), tagCompact: compact(tags.toLowerCase()),
          body: '', bodyKey: ''
        };
      });
      titlesState = 'ready';
      render();
      loadContent();
    }).catch(function () {
      titlesState = 'failed';
      render();
    });
  }

  function loadContent() {
    if (contentState === 'loading' || contentState === 'ready' || !input.value.trim()) return;
    contentState = 'loading';
    getJson(dialog.dataset.content).then(function (bodies) {
      posts.forEach(function (post, i) {
        post.body = decode(bodies[i] || '');
        post.bodyKey = post.body.toLowerCase();
      });
      contentState = 'ready';
      render();
    }).catch(function () {
      contentState = 'failed';
      render();
    });
  }

  // 제목, 태그, 본문 순으로 점수를 매김. 0이면 찾지 못한 글
  function score(post, query, words) {
    var joined = compact(query);
    if (joined && post.titleCompact.indexOf(joined) >= 0) return 400;
    var inTitle = 0, inTags = 0;
    var all = words.every(function (word) {
      var title = post.titleKey.indexOf(word) >= 0;
      var tag = post.tagKey.indexOf(word) >= 0;
      if (title) inTitle++;
      if (tag) inTags++;
      return title || tag || post.bodyKey.indexOf(word) >= 0;
    });
    if (all && inTitle === words.length) return 300;
    if (joined && post.tagCompact.indexOf(joined) >= 0) return 250;
    if (!all) return 0;
    var phrase = post.bodyKey.split(query).length - 1;
    return 100 + inTitle * 20 + inTags * 10 + Math.min(phrase, 50);
  }

  function highlight(parent, text, words) {
    var lower = text.toLowerCase();
    var at = 0;
    // 소문자로 바꿀 때 길이가 달라지는 글자가 있으면 강조하지 않음
    while (lower.length === text.length && at < text.length) {
      var start = -1, length = 0;
      words.forEach(function (word) {
        var found = lower.indexOf(word, at);
        if (found >= 0 && (start < 0 || found < start || (found === start && word.length > length))) {
          start = found;
          length = word.length;
        }
      });
      if (start < 0) break;
      parent.appendChild(document.createTextNode(text.slice(at, start)));
      var mark = document.createElement('mark');
      mark.textContent = text.slice(start, start + length);
      parent.appendChild(mark);
      at = start + length;
    }
    parent.appendChild(document.createTextNode(text.slice(at)));
  }

  function snippet(post, query, words) {
    if (!post.body) return '';
    var at = post.bodyKey.indexOf(query);
    for (var i = 0; at < 0 && i < words.length; i++) at = post.bodyKey.indexOf(words[i]);
    var start = Math.max(0, at - 40);
    return (start ? '…' : '') + post.body.slice(start, start + 150) + (start + 150 < post.body.length ? '…' : '');
  }

  function addFilter(id, label, count) {
    var button = document.createElement('button');
    button.type = 'button';
    button.textContent = label + ' ' + count;
    button.setAttribute('aria-pressed', String(section === id));
    button.dataset.filter = id;
    filters.appendChild(button);
  }

  function render() {
    var query = input.value.trim().toLowerCase().replace(/\s+/g, ' ');
    var focusedFilter = filters.contains(document.activeElement) ? section : null;
    list.textContent = '';
    filters.textContent = '';
    more.hidden = true;

    if (titlesState === 'failed') {
      status.textContent = '검색 정보를 불러오지 못했습니다. 검색창을 닫고 다시 열어 주세요.';
      return;
    }
    if (!query) {
      status.textContent = '검색어를 입력하세요.';
      return;
    }
    if (titlesState !== 'ready') {
      status.textContent = '불러오는 중입니다…';
      return;
    }

    var words = query.split(' ');
    var seen = {};
    var found = posts.map(function (post, i) {
      return { post: post, score: score(post, query, words), order: i };
    }).filter(function (item) {
      // 주소가 같은 글이 둘이면 실제로 게시되는 최신 글만 표시
      var known = seen[item.post.url];
      seen[item.post.url] = true;
      return !known && item.score > 0;
    })
      .sort(function (a, b) { return b.score - a.score || a.order - b.order; });

    var counts = {};
    found.forEach(function (item) { counts[item.post.section] = (counts[item.post.section] || 0) + 1; });
    if (section && !counts[section]) section = '';
    if (Object.keys(counts).length > 1) {
      addFilter('', '전체', found.length);
      Object.keys(sectionNames).forEach(function (id) {
        if (counts[id]) addFilter(id, sectionNames[id], counts[id]);
      });
      if (focusedFilter !== null) {
        var pressed = filters.querySelector('[aria-pressed="true"]');
        if (pressed) pressed.focus();
      }
    }

    var shown = section ? found.filter(function (item) { return item.post.section === section; }) : found;
    var text = shown.length ? '글 ' + shown.length + '개를 찾았습니다.' : '찾은 글이 없습니다.';
    if (contentState === 'loading') text = (shown.length ? text + ' ' : '') + '본문을 검색하는 중입니다…';
    if (contentState === 'failed') text += ' 본문은 불러오지 못해 제목과 태그에서만 찾았습니다.';
    status.textContent = text;

    shown.slice(0, limit).forEach(function (item) {
      var post = item.post;
      var row = document.createElement('li');
      var link = document.createElement('a');
      var title = document.createElement('span');
      var meta = document.createElement('span');
      var body = document.createElement('span');
      link.href = post.url;
      title.className = 'search-title';
      meta.className = 'search-meta';
      body.className = 'search-snippet';
      highlight(title, post.title, words);
      // 목차 글은 정렬용으로 2000년, 2010년 날짜를 쓰므로 날짜를 표시하지 않음
      meta.textContent = sectionNames[post.section] + (post.date > '2011' ? ' · ' + post.date : '');
      highlight(body, snippet(post, query, words), words);
      link.appendChild(title);
      link.appendChild(meta);
      link.appendChild(body);
      row.appendChild(link);
      list.appendChild(row);
    });
    more.hidden = shown.length <= limit;
  }

  function open() {
    if (dialog.open) return;
    dialog.showModal();
    document.documentElement.classList.add('search-is-open');
    input.focus();
    input.select();
    if (contentState === 'failed') contentState = 'idle';
    loadTitles();
    if (titlesState === 'ready') loadContent();
    render();
  }

  function search() {
    clearTimeout(timer);
    searched = input.value;
    limit = PAGE_SIZE;
    section = '';
    if (titlesState === 'ready') loadContent();
    render();
    dialog.scrollTop = 0;
  }

  openButton.addEventListener('click', open);
  document.getElementById('search-close').addEventListener('click', function () { dialog.close(); });
  dialog.addEventListener('close', function () {
    document.documentElement.classList.remove('search-is-open');
  });
  dialog.addEventListener('click', function (event) {
    if (event.target === dialog) dialog.close();
  });

  input.addEventListener('input', function () {
    clearTimeout(timer);
    timer = setTimeout(function () {
      search();
    }, 120);
  });

  filters.addEventListener('click', function (event) {
    var button = event.target.closest('button');
    if (!button) return;
    section = button.dataset.filter;
    limit = PAGE_SIZE;
    render();
  });

  more.addEventListener('click', function () {
    var next = limit;
    limit += PAGE_SIZE;
    render();
    var link = list.children[next] && list.children[next].querySelector('a');
    if (link) link.focus();
  });

  dialog.addEventListener('keydown', function (event) {
    if (event.isComposing) return;
    if (event.key === 'Enter' && event.target === input) {
      event.preventDefault();
      if (input.value !== searched) search();
      var first = list.querySelector('a');
      if (first) first.click();
      return;
    }
    var links = Array.prototype.slice.call(list.querySelectorAll('a'));
    if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return;
    var at = links.indexOf(document.activeElement);
    if (at < 0 && document.activeElement !== input) return;
    event.preventDefault();
    var next = at + (event.key === 'ArrowDown' ? 1 : -1);
    if (next < 0) input.focus();
    else if (links[next]) links[next].focus();
  });

  document.addEventListener('keydown', function (event) {
    if (event.key !== '/' || event.ctrlKey || event.metaKey || event.altKey) return;
    if (event.target.closest('input, textarea, select, [contenteditable]')) return;
    event.preventDefault();
    open();
  });
})();
