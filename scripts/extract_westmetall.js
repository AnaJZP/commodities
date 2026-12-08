// Rebuilds data/external/westmetall_monthend_2008_2026.csv.
// LME prices are licensed data, so the CSV should not be redistributed in a
// public repository. To regenerate it, open https://www.westmetall.com/en/markdaten.php
// in a browser, paste this script into the developer console, and save the
// downloaded file into data/external/. It keeps the last quote of each month.
(async () => {
  const fields = {Cu: 'LME_Cu_cash', Al: 'LME_Al_cash', Pb: 'LME_Pb_cash', Ni: 'LME_Ni_cash',
                  Sn: 'LME_Sn_cash', Zn: 'LME_Zn_cash', AuUSD: 'USD_ozt_London', AgEUR: 'Ag', EURUSD: 'Euro_EZB'};
  const lme = ['Cu', 'Al', 'Pb', 'Ni', 'Sn', 'Zn'];
  const mon = {January: 1, February: 2, March: 3, April: 4, May: 5, June: 6, July: 7, August: 8,
               September: 9, October: 10, November: 11, December: 12};
  const num = s => { const v = parseFloat(s.replace(/,/g, '')); return isFinite(v) ? v : null; };
  const lastYear = new Date().getFullYear();
  let csv = 'series,year,month,day,value1,value2\n';
  for (const [k, f] of Object.entries(fields)) {
    const rows = [];
    for (let y = 2008; y <= lastYear; y++) {
      const t = await (await fetch(`/en/markdaten.php?action=table&field=${f}&year=${y}`)).text();
      const doc = new DOMParser().parseFromString(t, 'text/html');
      for (const tr of doc.querySelectorAll('table tr')) {
        const td = [...tr.querySelectorAll('td')].map(x => x.textContent.trim());
        if (td.length < 2) continue;
        const m = td[0].match(/^(\d{1,2})\.\s+(\w+)\s+(\d{4})$/);
        if (!m) continue;
        rows.push([+m[3], mon[m[2]], +m[1], num(td[1]), td.length > 2 ? num(td[2]) : null]);
      }
      await new Promise(r => setTimeout(r, 150));
    }
    const last = {};
    for (const r of rows) {
      if (!(r[3] > 0) || (lme.includes(k) && !(r[4] > 0))) continue;
      const key = r[0] * 100 + r[1];
      if (!last[key] || r[2] > last[key][2]) last[key] = r;
    }
    for (const key of Object.keys(last).sort()) {
      const r = last[key];
      csv += `${k},${r[0]},${r[1]},${r[2]},${r[3]},${r[4] ?? ''}\n`;
    }
  }
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([csv], {type: 'text/csv'}));
  a.download = 'westmetall_monthend_2008_2026.csv';
  document.body.appendChild(a);
  a.click();
})();
