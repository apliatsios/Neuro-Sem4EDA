import json, sys
for f in sys.argv[1:]:
    R=json.load(open(f)); print('==',f,'PR-AUC',{k:round(v,3) for k,v in R['prauc'].items()})
    for k in ['lstm_raw','lstm_ns_sameTau','lstm_ns','gru_raw','gru_ns','tcn_raw','tcn_ns','iforest_raw','iforest_ns','soft_rules']:
        v=R[k]; print(f"{k:18s} P={v['P']:.3f} R={v['R']:.3f} F1={v['F1']:.3f} TP={v['TP']} FP={v['FP']} EDLT={v['EDLT_mean']:.1f} tau={v.get('tau')}")
    for k,v in R['rc'].items(): print(' RC',k,len(v),round(sum(a==b for a,b in v)/max(len(v),1),3))
    print(' policyB FP flagged unexplained',round(R['policyB_fp_flagged_unexplained'],3))
