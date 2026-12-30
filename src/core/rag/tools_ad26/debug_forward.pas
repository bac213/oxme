Procedure Caller(P: String);
Begin
  AppendLog('e:\\rwkk\\tools\\pcb-rag-judge-lab\\tools_ad26\\batch_run.log','CALLER_BEGIN');
End;
Procedure AppendLog(LogPath, Msg: String);
Var SL: TStringList;
Begin
 SL:=TStringList.Create;
 Try If FileExists(LogPath) Then SL.LoadFromFile(LogPath); SL.Add(Msg); SL.SaveToFile(LogPath); Finally SL.Free; End;
End;
Procedure RunDebug;
Begin
 AppendLog('e:\\rwkk\\tools\\pcb-rag-judge-lab\\tools_ad26\\batch_run.log','DEBUG_BEFORE');
 Caller('x');
 AppendLog('e:\\rwkk\\tools\\pcb-rag-judge-lab\\tools_ad26\\batch_run.log','DEBUG_AFTER');
 RunProcess('Client:Terminate');
End;
