import xlrd,subprocess
url='https://www.geocasehistoriesjournal.org/issues/volume-3-4/teaching-consolidation-case-study-of-preloading-with-vertical-drains'
raw=subprocess.check_output(['curl','-fsSL','--max-time','60','-A','SettlementBenchmark/1.0 (+https://github.com/yzhgofly/settlement-window-benchmark)','-e',url,url+'/data'])
sheets=xlrd.open_workbook(file_contents=raw).sheets()
for sheet in sheets:
    print('HEADER',sheet.name,sheet.nrows,sheet.ncols,[v[:55] for r in range(min(sheet.nrows,5)) for v in sheet.row_values(r) if isinstance(v,str) and v.strip()][:12])
