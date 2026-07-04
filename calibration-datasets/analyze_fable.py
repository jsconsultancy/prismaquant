import json, statistics
F="/home/jason/ofqwen/data/fable-all.jsonl"
TOY=frozenset({"calculator","create_calendar_event","create_channel","create_dashboard","create_invoice","create_return","create_ticket","deploy_service","draft_blog_post","export_csv","generate_financial_report","get_account_balance","get_contacts","get_content_calendar","get_customer_profile","get_employee","get_invoice","get_logs","get_meeting_notes","get_metrics","get_order_status","get_org_chart","get_payslip","get_service_health","get_shipping_status","get_stock_price","get_weather","list_containers","list_tickets","post_announcement","process_payment","publish_page","query_database","read_file","request_leave","resolve_ticket","restart_service","rollback_deploy","run_analytics","run_code","scale_service","schedule_meeting","search_files","send_email","send_slack_message","set_reminder","submit_timesheet","transfer_funds","translate_text","update_customer","upload_asset","web_search"})

def tool_names(tools):
    s=set()
    if not isinstance(tools,list): return s
    for t in tools:
        if not isinstance(t,dict): continue
        fn=t.get("function"); n=fn.get("name") if isinstance(fn,dict) else None
        if n is None: n=t.get("name")
        if isinstance(n,str) and n: s.add(n)
    return s

def called_tools(messages):
    """distinct tools ACTUALLY invoked in assistant tool_calls"""
    s=set()
    for m in messages:
        if not isinstance(m,dict): continue
        tcs=m.get("tool_calls")
        if isinstance(tcs,list):
            for tc in tcs:
                fn=tc.get("function") if isinstance(tc,dict) else None
                n=fn.get("name") if isinstance(fn,dict) else None
                if isinstance(n,str) and n: s.add(n)
    return s

rows=0; offered=[]; called=[]; nmsgs=[]; skipped_subset=0; no_tools=0
n_offered_ge8=0; n_called_ge3=0; passable_diverse=0
with open(F) as fh:
    for line in fh:
        line=line.strip()
        if not line: continue
        try: r=json.loads(line)
        except: continue
        msgs=r.get("messages"); tools=r.get("tools")
        if not isinstance(msgs,list) or not msgs: continue
        rows+=1
        names=tool_names(tools)
        cnames=called_tools(msgs)
        if not names: no_tools+=1
        nmsgs.append(len(msgs))
        offered.append(len(names))
        called.append(len(cnames))
        # v2 skip rule: skip if offered tools subset of toy set
        if names and names.issubset(TOY): skipped_subset+=1
        if len(names)>=8: n_offered_ge8+=1
        if len(cnames)>=3: n_called_ge3+=1
        # "tool-selection-diverse" candidate: offers many tools AND calls several distinct, NOT subset-of-toy
        if len(names)>=8 and len(cnames)>=3 and not (names and names.issubset(TOY)):
            passable_diverse+=1

def pct(v,n): return f"{100*v/n:.1f}%"
def dist(a):
    a=sorted(a); n=len(a)
    q=lambda p: a[min(n-1,int(p*n))]
    return f"min={a[0]} p25={q.__call__(.25)} med={a[n//2]} p75={q(.75)} p90={q(.9)} max={a[-1]} mean={statistics.mean(a):.1f}"

print(f"total traces parsed: {rows}")
print(f"traces with NO tools offered: {no_tools} ({pct(no_tools,rows)})")
print(f"OFFERED tools/trace:  {dist(offered)}")
print(f"CALLED  tools/trace:  {dist(called)}")
print(f"messages/trace:       {dist(nmsgs)}")
print(f"--- v2 anti-overfit skip rule (offered tools subset of toy set) ---")
print(f"  would be SKIPPED: {skipped_subset} ({pct(skipped_subset,rows)})  -> kept: {rows-skipped_subset}")
print(f"--- diversity buckets ---")
print(f"  traces offering >=8 distinct tools:   {n_offered_ge8} ({pct(n_offered_ge8,rows)})")
print(f"  traces calling  >=3 distinct tools:   {n_called_ge3} ({pct(n_called_ge3,rows)})")
print(f"  HIGH-tool-selection-diversity (offered>=8 AND called>=3 AND not toy-subset): {passable_diverse} ({pct(passable_diverse,rows)})")
# single-toolset session indicator: offered many but called only 0-1
narrow=sum(1 for o,c in zip(offered,called) if o>=4 and c<=1)
print(f"  NARROW (offered>=4 but called<=1 distinct): {narrow} ({pct(narrow,rows)})")
