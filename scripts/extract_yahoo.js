// Rebuild data/external/yahoo_front_month_daily.csv (post-sample proxies for
// energy, grains and platinum). Yahoo Finance data may not be redistributed, so
// the file is not part of the repository.
//
// How to use:
//   1. Open https://query1.finance.yahoo.com/v8/finance/chart/CL=F?range=5d&interval=1d
//      in a desktop browser (the page shows a short JSON answer).
//   2. Open the developer console on that page, paste this script and press Enter.
//   3. The browser downloads yahoo_front_month_daily.csv; move it to data/external/.
//
// The snapshot used in the paper was taken on 8 December 2026 and covers
// January 2000 to 7 December 2026 (step 6 uses months up to November 2026).

(async () => {
  const symbols = ["CL=F", "HO=F", "NG=F", "ZC=F", "ZW=F", "ZS=F", "PL=F"];
  const p1 = 946684800;                       // 2000-01-01
  const p2 = Math.floor(Date.now() / 1000);
  const rows = ["symbol,date,close"];
  for (const s of symbols) {
    const url = `https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(s)}` +
                `?period1=${p1}&period2=${p2}&interval=1d`;
    const j = await fetch(url).then(r => r.json());
    const r = j.chart.result[0];
    const close = r.indicators.quote[0].close;
    r.timestamp.forEach((t, i) => {
      if (close[i] != null) rows.push(`${s},${new Date(t * 1000).toISOString().slice(0, 10)},${close[i]}`);
    });
  }
  const blob = new Blob([rows.join("\n") + "\n"], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "yahoo_front_month_daily.csv";
  document.body.appendChild(a);
  a.click();
  console.log(`${rows.length - 1} rows written`);
})();
