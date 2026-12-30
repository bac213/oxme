Procedure LogLine(Msg: String);
Var
    SL: TStringList;
    LogPath: String;
Begin
    LogPath := 'e:\rwkk\tools\pcb-rag-judge-lab\tmp_ad26_smoke\smoke_status.txt';
    SL := TStringList.Create;
    Try
        If FileExists(LogPath) Then
            SL.LoadFromFile(LogPath);
        SL.Add(FormatDateTime('hh:nn:ss', Now) + ' | ' + Msg);
        SL.SaveToFile(LogPath);
    Finally
        SL.Free;
    End;
End;

Procedure RunSmokeExport;
Var
    WS: IWorkspace;
    Prj: IProject;
    PrjPath: String;
    OutJobPath: String;
    OutDoc: IServerDocument;
    FlatDoc: IDocument;
    CompCount, NetCount, DocCount: Integer;
Begin
    LogLine('STARTED RunSmokeExport');
    WS := GetWorkspace;
    If WS = Nil Then
    Begin
        LogLine('ERROR Workspace is Nil');
        Exit;
    End;

    PrjPath := 'e:\rwkk\tools\pcb-rag-judge-lab\tmp_ad26_smoke\project_copy\SL1 Xilinx Spartan-IIE PQ208 Rev1.02.PrjPcb';
    OutJobPath := 'e:\rwkk\tools\pcb-rag-judge-lab\tools_ad26\ad26_smoke.OutJob';

    LogLine('Opening project: ' + PrjPath);
    Prj := WS.DM_OpenProject(PrjPath, True);
    If Prj = Nil Then
    Begin
        LogLine('ERROR DM_OpenProject returned Nil');
        Exit;
    End;

    LogLine('Compiling project...');
    Prj.DM_Compile;
    DocCount := Prj.DM_LogicalDocumentCount;
    FlatDoc := Prj.DM_DocumentFlattened;
    CompCount := 0;
    NetCount := 0;
    If FlatDoc <> Nil Then
    Begin
        CompCount := FlatDoc.DM_ComponentCount;
        NetCount := FlatDoc.DM_NetCount;
    End;
    LogLine('Compiled OK | LogicalDocs=' + IntToStr(DocCount) + ' | Comps=' + IntToStr(CompCount) + ' | Nets=' + IntToStr(NetCount));

    LogLine('Adding OutJob to project & opening...');
    Prj.DM_AddSourceDocument(OutJobPath);
    OutDoc := Client.OpenDocument('OUTPUTJOB', OutJobPath);
    If OutDoc <> Nil Then
    Begin
        Client.ShowDocument(OutDoc);
        ResetParameters;
        AddStringParameter('Action', 'PublishToPDF');
        AddStringParameter('ObjectKind', 'OutputBatch');
        AddStringParameter('OutputMedium', 'PDF');
        AddStringParameter('DisableDialog', 'True');
        LogLine('Running WorkspaceManager:GenerateReport PublishToPDF...');
        RunProcess('WorkspaceManager:GenerateReport');
        LogLine('GenerateReport returned');
        Client.CloseDocument(OutDoc);
        Prj.DM_RemoveSourceDocument(OutJobPath);
    End
    Else
    Begin
        LogLine('ERROR Failed to open OutJob');
    End;

    LogLine('DONE_ALL - terminating AD26');
    ResetParameters;
    RunProcess('Client:Terminate');
End;
