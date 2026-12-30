Function JsonEsc(S: String): String;
Var
    I: Integer;
    Ch: Char;
    Res: String;
Begin
    Res := '';
    For I := 1 To Length(S) Do
    Begin
        Ch := S[I];
        If Ch = '\' Then Res := Res + '\\'
        Else If Ch = '"' Then Res := Res + '\"'
        Else If Ch = #13 Then Res := Res + '\r'
        Else If Ch = #10 Then Res := Res + '\n'
        Else If Ch = #9 Then Res := Res + '\t'
        Else If Ord(Ch) < 32 Then Res := Res + ' '
        Else Res := Res + Ch;
    End;
    Result := Res;
End;

Function SafeStr(V: String): String;
Begin
    Result := JsonEsc(V);
End;



Procedure AppendLog(LogPath, Msg: String);
Var
    SL: TStringList;
Begin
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

Procedure ExportPcbGeometry(PcbDocPath, OutJsonPath: String; LogPath: String);
Var
    Board: IPCB_Board;
    It: IPCB_BoardIterator;
    Obj: IPCB_Object;
    Comp: IPCB_Component;
    Pad: IPCB_Pad;
    PcbDoc: IServerDocument;
    BR: TCoordRect;
    Seg;
    SL: TStringList;
    FirstComp, FirstPad, FirstOutline: Boolean;
    RefStr, FootStr, LayerStr, NetStr, PadName: String;
    X, Y, MinX, MinY, MaxX, MaxY, SX, SY: Double;
    I: Integer;
Begin
    SL := TStringList.Create;
    PcbDoc := Nil;
    Try
        AppendLog(LogPath, 'PCB_GEOMETRY_OPEN | ' + PcbDocPath);
        PcbDoc := Client.GetDocumentByPath(PcbDocPath);
        If PcbDoc = Nil Then
        Begin
            AppendLog(LogPath, 'PCB_GEOMETRY_CALL_OPENDOCUMENT');
            PcbDoc := Client.OpenDocument('PCB', PcbDocPath);
        End;
        If PcbDoc = Nil Then
        Begin
            AppendLog(LogPath, 'PCB_GEOMETRY_ERR_OPEN | ' + PcbDocPath);
            Exit;
        End;
        AppendLog(LogPath, 'PCB_GEOMETRY_CALL_SHOWDOCUMENT');
        Client.ShowDocument(PcbDoc);
        AppendLog(LogPath, 'PCB_GEOMETRY_SHOWDOCUMENT_OK');
        Board := PCBServer.GetPCBBoardByPath(PcbDocPath);
        If Board = Nil Then Board := PCBServer.GetCurrentPCBBoard;
        If Board = Nil Then
        Begin
            AppendLog(LogPath, 'PCB_GEOMETRY_ERR_BOARD | ' + PcbDocPath);
            Exit;
        End;

        SL.Add('{');
        SL.Add('  "geometry_source": "AD26_PCBSERVER_NATIVE",');
        SL.Add('  "pcbdoc_path": "' + JsonEsc(PcbDocPath) + '",');
        SL.Add('  "board_outline_mm": [');
        FirstOutline := True;
        For I := 0 To Board.BoardOutline.PointCount Do
        Begin
            Seg := Board.BoardOutline.Segments[I];
            If Not FirstOutline Then SL.Add('    ,');
            FirstOutline := False;
            SL.Add('    [' + FloatToStr(CoordToMMs(Seg.VX)) + ',' + FloatToStr(CoordToMMs(Seg.VY)) + ']');
        End;
        SL.Add('  ],');

        SL.Add('  "components": [');
        FirstComp := True;
        It := Board.BoardIterator_Create;
        Try
            It.AddFilter_ObjectSet(MkSet(eComponentObject));
            It.AddFilter_LayerSet(AllLayers);
            It.AddFilter_Method(eProcessAll);
            Obj := It.FirstPCBObject;
            While Obj <> Nil Do
            Begin
                Comp := Obj;
                RefStr := ''; FootStr := ''; LayerStr := '';
                Try RefStr := Comp.Name.Text; Except End;
                Try FootStr := Comp.Pattern; Except End;
                Try LayerStr := Layer2String(Comp.Layer); Except End;
                BR := Comp.BoundingRectangleNoNameComment;
                X := CoordToMMs(Comp.X); Y := CoordToMMs(Comp.Y);
                MinX := CoordToMMs(BR.Left); MinY := CoordToMMs(BR.Bottom);
                MaxX := CoordToMMs(BR.Right); MaxY := CoordToMMs(BR.Top);
                If Not FirstComp Then SL.Add('    ,');
                FirstComp := False;
                SL.Add('    {"ref":"' + SafeStr(RefStr) + '","footprint":"' + SafeStr(FootStr)
                    + '","x_mm":' + FloatToStr(X) + ',"y_mm":' + FloatToStr(Y)
                    + ',"rotation_deg":' + FloatToStr(Comp.Rotation) + ',"layer":"' + SafeStr(LayerStr)
                    + '","bbox_mm":[' + FloatToStr(MinX) + ',' + FloatToStr(MinY) + ','
                    + FloatToStr(MaxX) + ',' + FloatToStr(MaxY) + ']}');
                Obj := It.NextPCBObject;
            End;
        Finally
            Board.BoardIterator_Destroy(It);
        End;
        SL.Add('  ],');

        SL.Add('  "pads": [');
        FirstPad := True;
        It := Board.BoardIterator_Create;
        Try
            It.AddFilter_ObjectSet(MkSet(ePadObject));
            It.AddFilter_LayerSet(AllLayers);
            It.AddFilter_Method(eProcessAll);
            Obj := It.FirstPCBObject;
            While Obj <> Nil Do
            Begin
                Pad := Obj;
                RefStr := ''; NetStr := ''; PadName := ''; LayerStr := '';
                Try If Pad.Component <> Nil Then RefStr := Pad.Component.Name.Text; Except End;
                Try PadName := Pad.Name; Except End;
                Try If Pad.Net <> Nil Then NetStr := Pad.Net.Name; Except End;
                Try LayerStr := Layer2String(Pad.Layer); Except End;
                X := CoordToMMs(Pad.X); Y := CoordToMMs(Pad.Y);
                SX := CoordToMMs(Pad.TopXSize); SY := CoordToMMs(Pad.TopYSize);
                If Not FirstPad Then SL.Add('    ,');
                FirstPad := False;
                SL.Add('    {"ref":"' + SafeStr(RefStr) + '","pad_name":"' + SafeStr(PadName)
                    + '","net":"' + SafeStr(NetStr) + '","x_mm":' + FloatToStr(X)
                    + ',"y_mm":' + FloatToStr(Y) + ',"size_x_mm":' + FloatToStr(SX)
                    + ',"size_y_mm":' + FloatToStr(SY) + ',"layer":"' + SafeStr(LayerStr)
                    + '","is_smd":' + LowerCase(BoolToStr(Pad.HoleSize = 0, True)) + '}');
                Obj := It.NextPCBObject;
            End;
        Finally
            Board.BoardIterator_Destroy(It);
        End;
        SL.Add('  ]');
        SL.Add('}');
        SL.SaveToFile(OutJsonPath);
        AppendLog(LogPath, 'PCB_GEOMETRY_NATIVE_OK | ' + OutJsonPath);
    Finally
        If PcbDoc <> Nil Then Client.CloseDocument(PcbDoc);
        SL.Free;
    End;
End;

Procedure ExportSchGeometry(Prj: IProject; OutJsonPath: String; LogPath: String);
Var
    SL: TStringList;
    I, J: Integer;
    Doc: IDocument;
    Comp: IComponent;
    KindStr, RefStr, OrientStr: String;
    X, Y: Double;
    FirstSheet, FirstSym: Boolean;
Begin
    SL := TStringList.Create;
    Try
        SL.Add('{');
        SL.Add('  "sheets": [');
        FirstSheet := True;
        For I := 0 To Prj.DM_LogicalDocumentCount - 1 Do
        Begin
            Doc := Prj.DM_LogicalDocuments(I);
            If Doc = Nil Then Continue;
            KindStr := '';
            Try KindStr := UpperCase(Doc.DM_DocumentKind); Except KindStr := ''; End;
            If KindStr <> 'SCH' Then Continue;
            If Not FirstSheet Then SL.Add('    ,');
            FirstSheet := False;
            SL.Add('    {"file":"' + JsonEsc(Doc.DM_FileName) + '","symbols":[');
            FirstSym := True;
            For J := 0 To Doc.DM_ComponentCount - 1 Do
            Begin
                Comp := Doc.DM_Components(J);
                If Comp = Nil Then Continue;
                RefStr := ''; OrientStr := '';
                Try RefStr := Comp.DM_LogicalDesignator; Except End;
                Try OrientStr := Comp.DM_Orientation; Except End;
                X := 0; Y := 0;
                Try X := Comp.DM_X; Except End;
                Try Y := Comp.DM_Y; Except End;
                If Not FirstSym Then SL.Add('      ,');
                FirstSym := False;
                SL.Add('      {"ref":"' + JsonEsc(RefStr) + '","x":' + FloatToStr(X)
                    + ',"y":' + FloatToStr(Y) + ',"orientation":"' + JsonEsc(OrientStr)
                    + '","mirrored":false}');
            End;
            SL.Add('    ],"ports":[]}');
        End;
        SL.Add('  ]');
        SL.Add('}');
        SL.SaveToFile(OutJsonPath);
        AppendLog(LogPath, 'SCH_GEOMETRY_OK | ' + OutJsonPath);
    Finally
        SL.Free;
    End;
End;

Procedure ExportCompiledIR(Prj: IProject; OutJsonPath, LogPath: String);
Var
    SL: TStringList;
    I, J, K, P: Integer;
    Doc: IDocument;
    Comp: IComponent;
    Pin: IPin;
    Param: IParameter;
    FirstSheet, FirstComp, FirstPin, FirstParam: Boolean;
    RefStr, FpStr, DescStr, PName, PVal, NetStr, KindStr: String;
Begin
    SL := TStringList.Create;
    Try
        SL.Add('{');
        SL.Add('  "project": "' + JsonEsc(Prj.DM_ProjectFullPath) + '",');
        SL.Add('  "sheets": [');
        FirstSheet := True;
        For I := 0 To Prj.DM_LogicalDocumentCount - 1 Do
        Begin
            Doc := Prj.DM_LogicalDocuments(I);
            If Doc = Nil Then Continue;
            KindStr := '';
            Try KindStr := UpperCase(Doc.DM_DocumentKind); Except KindStr := ''; End;
            If KindStr <> 'SCH' Then Continue;

            If Not FirstSheet Then SL.Add('    ,');
            FirstSheet := False;
            SL.Add('    {');
            SL.Add('      "file": "' + JsonEsc(Doc.DM_FileName) + '",');
            SL.Add('      "component_count": ' + IntToStr(Doc.DM_ComponentCount) + ',');
            SL.Add('      "net_count": ' + IntToStr(Doc.DM_NetCount) + ',');
            SL.Add('      "components": [');
            FirstComp := True;
            For J := 0 To Doc.DM_ComponentCount - 1 Do
            Begin
                Comp := Doc.DM_Components(J);
                If Comp = Nil Then Continue;
                RefStr := ''; FpStr := ''; DescStr := '';
                Try RefStr := Comp.DM_LogicalDesignator; Except End;
                Try FpStr := Comp.DM_Footprint; Except End;
                Try DescStr := Comp.DM_Description; Except End;

                If Not FirstComp Then SL.Add('        ,');
                FirstComp := False;
                SL.Add('        {');
                SL.Add('          "ref": "' + JsonEsc(RefStr) + '",');
                SL.Add('          "footprint": "' + JsonEsc(FpStr) + '",');
                SL.Add('          "description": "' + JsonEsc(DescStr) + '",');
                SL.Add('          "params": {');
                FirstParam := True;
                For P := 0 To Comp.DM_ParameterCount - 1 Do
                Begin
                    Param := Comp.DM_Parameters(P);
                    If Param = Nil Then Continue;
                    PName := ''; PVal := '';
                    Try PName := Trim(Param.DM_Name); Except End;
                    Try PVal := Trim(Param.DM_Value); Except End;
                    If (PName = '') Or (PVal = '') Then Continue;
                    If Not FirstParam Then SL.Add('            ,');
                    FirstParam := False;
                    SL.Add('            "' + JsonEsc(PName) + '": "' + JsonEsc(PVal) + '"');
                End;
                SL.Add('          },');
                SL.Add('          "pins": [');
                FirstPin := True;
                For K := 0 To Comp.DM_PinCount - 1 Do
                Begin
                    Pin := Comp.DM_Pins(K);
                    If Pin = Nil Then Continue;
                    NetStr := '';
                    Try NetStr := Pin.DM_FlattenedNetName; Except
                        Try NetStr := Pin.DM_NetName; Except NetStr := ''; End;
                    End;
                    If Not FirstPin Then SL.Add('            ,');
                    FirstPin := False;
                    SL.Add('            {"num":"' + JsonEsc(Pin.DM_PinNumber)
                         + '","name":"' + JsonEsc(Pin.DM_PinName)
                         + '","net":"' + JsonEsc(NetStr) + '"}');
                End;
                SL.Add('          ]');
                SL.Add('        }');
            End;
            SL.Add('      ]');
            SL.Add('    }');
        End;
        SL.Add('  ]');
        SL.Add('}');
        SL.SaveToFile(OutJsonPath);
    Finally
        SL.Free;
    End;
End;

Procedure RunBatchExport;
Var
    WS: IWorkspace;
    Prj: IProject;
    Jobs: TStringList;
    I, P1, P2, P3: Integer;
    Line, Rest, PrjPath, JobOutJob, OutIrPath, PcbDocPath, LogPath, OutDir, PcbGeoPath, SchGeoPath: String;
    OutDoc, PcbDoc: IServerDocument;
Begin
    LogPath := 'e:\rwkk\tools\pcb-rag-judge-lab\tools_ad26\batch_run.log';
    AppendLog(LogPath, 'BATCH_START');
    WS := GetWorkspace;
    If WS = Nil Then
    Begin
        AppendLog(LogPath, 'ERROR Workspace Nil');
        Exit;
    End;

    Jobs := TStringList.Create;
    Try
        Jobs.LoadFromFile('e:\rwkk\tools\pcb-rag-judge-lab\tools_ad26\batch_jobs.txt');

        For I := 0 To Jobs.Count - 1 Do
        Begin
            Line := Trim(Jobs[I]);
            If (Line = '') Or (Copy(Line, 1, 1) = '#') Then Continue;
            P1 := Pos('|', Line);
            If P1 <= 1 Then Continue;
            PrjPath := Trim(Copy(Line, 1, P1 - 1));
            Rest := Copy(Line, P1 + 1, Length(Line));
            P2 := Pos('|', Rest);
            If P2 <= 1 Then Continue;
            JobOutJob := Trim(Copy(Rest, 1, P2 - 1));
            Rest := Copy(Rest, P2 + 1, Length(Rest));
            P3 := Pos('|', Rest);
            If P3 > 0 Then
            Begin
                OutIrPath := Trim(Copy(Rest, 1, P3 - 1));
                PcbDocPath := Trim(Copy(Rest, P3 + 1, Length(Rest)));
            End
            Else
            Begin
                OutIrPath := Trim(Rest);
                PcbDocPath := '';
            End;

            AppendLog(LogPath, 'JOB_OPEN | ' + PrjPath);
            Try
                PcbDoc := Nil;
                If PcbDocPath <> '' Then
                Begin
                    AppendLog(LogPath, 'JOB_PCB_PREOPEN | ' + PcbDocPath);
                    PcbDoc := Client.GetDocumentByPath(PcbDocPath);
                    If PcbDoc = Nil Then PcbDoc := Client.OpenDocument('PCB', PcbDocPath);
                    If PcbDoc <> Nil Then Client.ShowDocument(PcbDoc);
                    AppendLog(LogPath, 'JOB_PCB_PREOPEN_OK');
                End;
                Prj := WS.DM_OpenProject(PrjPath, True);
                If Prj = Nil Then
                Begin
                    AppendLog(LogPath, 'JOB_ERR_OPEN | ' + PrjPath);
                    Continue;
                End;

                AppendLog(LogPath, 'JOB_COMPILE');
                Prj.DM_Compile;
                AppendLog(LogPath, 'JOB_IR_BEGIN | docs=' + IntToStr(Prj.DM_LogicalDocumentCount));
                ExportCompiledIR(Prj, OutIrPath, LogPath);
                AppendLog(LogPath, 'JOB_IR_OK | ' + OutIrPath);
                OutDir := ExtractFilePath(OutIrPath);
                PcbGeoPath := OutDir + 'ad26_pcb_geometry.json';
                SchGeoPath := OutDir + 'ad26_sch_geometry.json';
                AppendLog(LogPath, 'JOB_GEOM_START | ' + PcbDocPath);
                If PcbDocPath <> '' Then
                    ExportPcbGeometry(PcbDocPath, PcbGeoPath, LogPath)
                Else
                    AppendLog(LogPath, 'PCB_GEOMETRY_SKIP | no PcbDoc path in job line');
                AppendLog(LogPath, 'JOB_GEOM_END');
                If False Then
                    AppendLog(LogPath, '');

                Prj.DM_AddSourceDocument(JobOutJob);
                OutDoc := Client.OpenDocument('OUTPUTJOB', JobOutJob);
                If OutDoc <> Nil Then
                Begin
                    Client.ShowDocument(OutDoc);
                    ResetParameters;
                    AddStringParameter('Action', 'PublishToPDF');
                    AddStringParameter('ObjectKind', 'OutputBatch');
                    AddStringParameter('OutputMedium', 'PDF');
                    AddStringParameter('DisableDialog', 'True');
                    RunProcess('WorkspaceManager:GenerateReport');
                    Client.CloseDocument(OutDoc);
                    Prj.DM_RemoveSourceDocument(JobOutJob);
                    AppendLog(LogPath, 'JOB_PDF_OK | ' + JobOutJob);
                End
                Else
                Begin
                    AppendLog(LogPath, 'JOB_ERR_OUTJOB | ' + JobOutJob);
                End;
            Except
                AppendLog(LogPath, 'JOB_EXCEPTION | ' + PrjPath);
            End;
        End;
    Finally
        Jobs.Free;
    End;

    AppendLog(LogPath, 'BATCH_DONE');
    ResetParameters;
    RunProcess('Client:Terminate');
End;



Procedure RunNativePcbGeometry;
Var
    D: IServerDocument;
    B: IPCB_Board;
    P: String;
Begin
    P := 'e:\rwkk\tools\pcb-rag-judge-lab\altium_flagships\repos\ODriveHardware\v3\PCB.PcbDoc';
    AppendLog('e:\rwkk\tools\pcb-rag-judge-lab\tools_ad26\batch_run.log', 'NATIVE_TEST_BEFORE_OPEN');
    D := Client.OpenDocument('PCB', P);
    AppendLog('e:\rwkk\tools\pcb-rag-judge-lab\tools_ad26\batch_run.log', 'NATIVE_TEST_AFTER_OPEN');
    If D = Nil Then Exit;
    Client.ShowDocument(D);
    AppendLog('e:\rwkk\tools\pcb-rag-judge-lab\tools_ad26\batch_run.log', 'NATIVE_TEST_AFTER_SHOW');
    B := PCBServer.GetPCBBoardByPath(P);
    If B = Nil Then B := PCBServer.GetCurrentPCBBoard;
    If B <> Nil Then
        AppendLog('e:\rwkk\tools\pcb-rag-judge-lab\tools_ad26\batch_run.log', 'NATIVE_TEST_BOARD_OK')
    Else
        AppendLog('e:\rwkk\tools\pcb-rag-judge-lab\tools_ad26\batch_run.log', 'NATIVE_TEST_BOARD_NIL');
    AppendLog('e:\rwkk\tools\pcb-rag-judge-lab\tools_ad26\batch_run.log', 'NATIVE_TEST_CALL_EXPORT');
    ExportPcbGeometry(P, 'e:\rwkk\tools\pcb-rag-judge-lab\altium_flagships\exports\odrive_v3\ad26_pcb_geometry.json', 'e:\rwkk\tools\pcb-rag-judge-lab\tools_ad26\batch_run.log');
    AppendLog('e:\rwkk\tools\pcb-rag-judge-lab\tools_ad26\batch_run.log', 'NATIVE_TEST_EXPORT_RETURNED');
    Client.CloseDocument(D);
    AppendLog('e:\rwkk\tools\pcb-rag-judge-lab\tools_ad26\batch_run.log', 'NATIVE_TEST_DONE');
End;

Procedure RunNativePcbGeometry2;
Var
    D: IServerDocument;
    B: IPCB_Board;
    It: IPCB_BoardIterator;
    O: IPCB_Object;
    NComp, NPad, I: Integer;
    P: String;
Begin
    P := 'e:\\rwkk\\tools\\pcb-rag-judge-lab\\altium_flagships\\repos\\ODriveHardware\\v3\\PCB.PcbDoc';
    AppendLog('e:\\rwkk\\tools\\pcb-rag-judge-lab\\tools_ad26\\batch_run.log', 'NATIVE2_BEFORE_OPEN');
    D := Client.OpenDocument('PCB', P);
    AppendLog('e:\\rwkk\\tools\\pcb-rag-judge-lab\\tools_ad26\\batch_run.log', 'NATIVE2_AFTER_OPEN');
    If D = Nil Then Exit;
    Client.ShowDocument(D);
    AppendLog('e:\\rwkk\\tools\\pcb-rag-judge-lab\\tools_ad26\\batch_run.log', 'NATIVE2_AFTER_SHOW');
    B := PCBServer.GetPCBBoardByPath(P);
    If B = Nil Then B := PCBServer.GetCurrentPCBBoard;
    If B = Nil Then Begin AppendLog('e:\\rwkk\\tools\\pcb-rag-judge-lab\\tools_ad26\\batch_run.log', 'NATIVE2_BOARD_NIL'); Exit; End;
    AppendLog('e:\\rwkk\\tools\\pcb-rag-judge-lab\\tools_ad26\\batch_run.log', 'NATIVE2_BOARD_OK');
    AppendLog('e:\\rwkk\\tools\\pcb-rag-judge-lab\\tools_ad26\\batch_run.log', 'NATIVE2_OUTLINE_BEGIN');
    I := B.BoardOutline.PointCount;
    AppendLog('e:\\rwkk\\tools\\pcb-rag-judge-lab\\tools_ad26\\batch_run.log', 'NATIVE2_OUTLINE_COUNT=' + IntToStr(I));
    NComp := 0;
    It := B.BoardIterator_Create;
    It.AddFilter_ObjectSet(MkSet(eComponentObject));
    It.AddFilter_LayerSet(AllLayers);
    It.AddFilter_Method(eProcessAll);
    O := It.FirstPCBObject;
    While O <> Nil Do Begin NComp := NComp + 1; O := It.NextPCBObject; End;
    B.BoardIterator_Destroy(It);
    AppendLog('e:\\rwkk\\tools\\pcb-rag-judge-lab\\tools_ad26\\batch_run.log', 'NATIVE2_COMPONENTS=' + IntToStr(NComp));
    NPad := 0;
    It := B.BoardIterator_Create;
    It.AddFilter_ObjectSet(MkSet(ePadObject));
    It.AddFilter_LayerSet(AllLayers);
    It.AddFilter_Method(eProcessAll);
    O := It.FirstPCBObject;
    While O <> Nil Do Begin NPad := NPad + 1; O := It.NextPCBObject; End;
    B.BoardIterator_Destroy(It);
    AppendLog('e:\\rwkk\\tools\\pcb-rag-judge-lab\\tools_ad26\\batch_run.log', 'NATIVE2_PADS=' + IntToStr(NPad));
    Client.CloseDocument(D);
    AppendLog('e:\\rwkk\\tools\\pcb-rag-judge-lab\\tools_ad26\\batch_run.log', 'NATIVE2_DONE');
End;
