import xlrd,subprocess
url='https://www.geocasehistoriesjournal.org/issues/volume-3-4/teaching-consolidation-case-study-of-preloading-with-vertical-drains'
raw=subprocess.check_output(['curl','-fsSL','--max-time','60','-A','SettlementBenchmark/1.0 (+https://github.com/yzhgofly/settlement-window-benchmark)','-e',url,url+'/data'])
sheets=xlrd.open_workbook(file_contents=raw).sheets()
