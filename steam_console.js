/* 스팀 마스터 듀얼 한국어 리뷰 수집 (브라우저 콘솔용)
 *
 * 스팀이 공개 appreviews JSON API를 닫아서, 커뮤니티 리뷰 페이지의
 * homecontent 엔드포인트를 userreviewscursor 로 페이징하며 긁는다.
 *
 * 영어 리뷰를 받으려면 아래 REVIEW_LANG 을 "english" 로 바꾸면 된다.
 * (l=koreana 는 그대로 둔다. 응답의 날짜를 연도 포함 한국어 형식으로 받기 위한 것이고,
 *  어떤 언어의 리뷰를 받을지는 filterLanguage 가 정한다.)
 *
 * 사용법
 *   1) 아래 주소를 연다 (끝의 filterLanguage 를 english 로 바꾸면 영어)
 *      https://steamcommunity.com/app/1449850/reviews/?browsefilter=mostrecent&filterLanguage=koreana
 *   2) F12 -> Console 탭
 *   3) 크롬이면 콘솔에 allow pasting 입력 후 엔터 (처음 한 번만)
 *   4) 이 파일 전체를 붙여넣고 엔터
 *   5) 약 6분 뒤 reviews_steam_ko.csv 가 자동 다운로드됨
 *
 * 중간에 멈추고 싶으면 콘솔에 __stopSteam = true 입력.
 * 그때까지 모은 분량이 저장된다.
 */
window.__stopSteam = false;

(async () => {
  const APP_ID = 1449850;
  const REVIEW_LANG = "english";          // "koreana" 또는 "english"
  const LANG_TAG = REVIEW_LANG === "english" ? "en" : "ko";
  const BASE = `https://steamcommunity.com/app/${APP_ID}/homecontent/`;
  const SLEEP_MS = 400;
  const MAX_PAGES = 2000;   // 안전장치

  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  // 응답에 들어 있는 MoreContentForm 에서 다음 페이지 URL을 만든다
  function formToUrl(form) {
    if (!form) return null;
    const p = new URLSearchParams();
    for (const i of form.querySelectorAll("input[name]")) p.set(i.name, i.value);
    if (!p.get("userreviewscursor")) return null;
    p.set("l", "koreana");               // 날짜를 연도 포함 한국어로 받기 위해 고정
    p.set("filterLanguage", REVIEW_LANG);
    p.set("browsefilter", "mostrecent");
    p.set("appid", String(APP_ID));
    p.set("appHubSubSection", "10");
    p.set("forceanon", "1");
    return BASE + "?" + p.toString();
  }

  function firstPageUrl() {
    const p = new URLSearchParams({
      userreviewsoffset: "0", p: "1", numperpage: "10",
      browsefilter: "mostrecent", appid: String(APP_ID), appHubSubSection: "10",
      l: "koreana", filterLanguage: REVIEW_LANG, searchText: "", forceanon: "1",
    });
    return BASE + "?" + p.toString();
  }

  const pad = (n) => String(n).padStart(2, "0");

  function parseDate(txt) {
    // "게시 일시: 2026년 11월 8일" / 연도가 없으면 올해로 간주
    const withYear = txt.match(/(\d{4})\s*년\s*(\d{1,2})\s*월\s*(\d{1,2})\s*일/);
    if (withYear) {
      return `${withYear[1]}-${pad(withYear[2])}-${pad(withYear[3])}`;
    }
    const noYear = txt.match(/(\d{1,2})\s*월\s*(\d{1,2})\s*일/);
    if (noYear) {
      return `${new Date().getFullYear()}-${pad(noYear[1])}-${pad(noYear[2])}`;
    }
    return "";
  }

  function parseHelpful(el) {
    if (!el) return 0;
    const clone = el.cloneNode(true);
    clone.querySelectorAll(".review_award_aggregated").forEach((n) => n.remove());
    const t = clone.textContent.replace(/,/g, "");
    if (/아직|No one/.test(t)) return 0;
    // "총 12명 중 10명이 이 평가가 유용하다고 ..." -> 10
    const ko = t.match(/중\s*(\d+)\s*명/);
    if (ko) return parseInt(ko[1], 10);
    // "10 of 12 people found this review helpful"
    const en = t.match(/(\d+)\s+of\s+\d+/);
    if (en) return parseInt(en[1], 10);
    const any = t.match(/(\d+)/);
    return any ? parseInt(any[1], 10) : 0;
  }

  function parseCards(root) {
    return Array.from(root.querySelectorAll(".apphub_Card")).map((c) => {
      const m = (c.getAttribute("data-modal-content-url") || "")
        .match(/\/(?:profiles|id)\/([^/]+)\//);
      const dateTxt = (c.querySelector(".date_posted")?.textContent || "").trim();
      let body = (c.querySelector(".apphub_CardTextContent")?.innerText || "").trim();
      body = body.replace(/^\s*(게시 일시|Posted)\s*:.*$/m, "").trim();
      const title = (c.querySelector(".title")?.textContent || "").trim();
      const hoursTxt = (c.querySelector(".hours")?.textContent || "").trim();
      const hours = (hoursTxt.match(/([\d.,]+)/) || [, ""])[1].replace(/,/g, "");
      return {
        source: "steam",
        lang: LANG_TAG,
        review_id: m ? m[1] : "",
        date: parseDate(dateTxt),
        // 스팀은 별점이 없고 추천/비추천. 구글 플레이의 1~5점과 의미가 다르다
        score: /비추천|Not Recommended/.test(title) ? 0 : 1,
        content: body.replace(/[\r\n\t]+/g, " ").trim(),
        thumbs_up: parseHelpful(c.querySelector(".found_helpful")),
        app_version: "",
        hours_played: hours,
      };
    }).filter((r) => r.review_id && r.content);
  }

  const seen = new Set();
  const rows = [];
  let url = firstPageUrl();
  let pages = 0;
  let emptyStreak = 0;

  console.log("수집 시작. 중단하려면 __stopSteam = true 입력");

  while (url && pages < MAX_PAGES && !window.__stopSteam) {
    let doc;
    try {
      const res = await fetch(url, { credentials: "include" });
      const txt = await res.text();
      doc = new DOMParser().parseFromString(txt, "text/html");
    } catch (e) {
      console.error("요청 실패, 5초 후 재시도:", e);
      await sleep(5000);
      continue;
    }

    const cards = parseCards(doc);
    let added = 0;
    for (const r of cards) {
      if (seen.has(r.review_id)) continue;
      seen.add(r.review_id);
      rows.push(r);
      added++;
    }

    pages++;
    if (cards.length === 0) {
      emptyStreak++;
      if (emptyStreak >= 2) { console.log("빈 응답 반복. 종료"); break; }
    } else {
      emptyStreak = 0;
    }

    if (pages % 10 === 0 || added === 0) {
      const last = rows.length ? rows[rows.length - 1].date : "-";
      console.log(`  ${pages}페이지 / 누적 ${rows.length}건 / 현재 날짜 ${last}`);
    }

    const forms = doc.querySelectorAll("form[id^=MoreContentForm]");
    const next = formToUrl(forms[forms.length - 1]);
    if (!next || next === url) { console.log("마지막 페이지 도달"); break; }
    url = next;
    await sleep(SLEEP_MS);
  }

  if (rows.length === 0) {
    console.warn("0건입니다. 리뷰 페이지에서 실행했는지 확인해 주세요.");
    return;
  }

  const FIELDS = ["source", "lang", "review_id", "date", "score", "content",
                  "thumbs_up", "app_version", "hours_played"];
  const esc = (v) => `"${String(v).replace(/"/g, '""')}"`;
  const csv = "﻿" + [
    FIELDS.join(","),
    ...rows.map((r) => FIELDS.map((f) => esc(r[f])).join(",")),
  ].join("\r\n");

  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8;" }));
  const fname = `reviews_steam_${LANG_TAG}.csv`;
  a.download = fname;
  document.body.appendChild(a);
  a.click();
  a.remove();

  const dates = rows.map((r) => r.date).filter(Boolean).sort();
  console.log(`완료: ${rows.length}건 (${dates[0]} ~ ${dates[dates.length - 1]})`);
  console.log(`${fname} 다운로드됨`);
})();
