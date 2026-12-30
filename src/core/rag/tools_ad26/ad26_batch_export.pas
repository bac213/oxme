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

Function IsCopperLayerStr(L: String): Boolean;
Begin
    Result := (L = 'Top Layer') Or (L = 'Bottom Layer')
        Or (Pos('Mid-Layer', L) = 1) Or (Pos('Internal Plane', L) = 1);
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

Procedure ExportPcbGeometryV2(PcbDocPath, OutJsonPath: String; LogPath: String);
Var
    Board: IPCB_Board;
    It: IPCB_BoardIterator;
    Obj: IPCB_Object;
    Comp: IPCB_Component;
    Pad: IPCB_Pad;
    Trk: IPCB_Track;
    ViaObj: IPCB_Via;
    PcbDoc: IServerDocument;
    BR: TCoordRect;
    Seg;
    SL: TStringList;
    FirstComp, FirstPad, FirstOutline, FirstTrk, FirstVia: Boolean;
    RefStr, FootStr, LayerStr, LowL, HighL, NetStr, PadName: String;
    X, Y, X1, Y1, X2, Y2, MinX, MinY, MaxX, MaxY, SX, SY, HoleMM, WMM, VSize, VHole: Double;
    I, SigLayers, PlaneLayers, TrkCount, ViaCount, MaxTracks, MaxVias: Integer;
    Stack;
    LObj;
Begin
    SL := TStringList.Create;
    PcbDoc := Nil;
    MaxTracks := 60000;
    MaxVias := 20000;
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
        AppendLog(LogPath, 'PCB_GEOMETRY_OPENED_OK');
        Client.ShowDocument(PcbDoc);
        AppendLog(LogPath, 'PCB_GEOMETRY_SHOWN_OK');
        Board := PCBServer.GetPCBBoardByPath(PcbDocPath);
        If Board = Nil Then Board := PCBServer.GetCurrentPCBBoard;
        If Board = Nil Then
        Begin
            AppendLog(LogPath, 'PCB_GEOMETRY_ERR_BOARD | ' + PcbDocPath);
            Exit;
        End;

        AppendLog(LogPath, 'PCB_BOARD_GOT_OK');
        SigLayers := 0;
        PlaneLayers := 0;
        LayerStr := '';
        Try
            Stack := Board.LayerStack_V7;
            If Stack <> Nil Then
            Begin
                LObj := Stack.FirstLayer;
                While LObj <> Nil Do
                Begin
                    NetStr := '';
                    Try NetStr := LObj.Name; Except End;
                    If NetStr = '' Then
                        Try NetStr := Layer2String(LObj.LayerID); Except End;
                    If Pos('Internal Plane', NetStr) = 1 Then
                        Inc(PlaneLayers)
                    Else If (NetStr = 'Top Layer') Or (NetStr = 'Bottom Layer') Or (Pos('Mid-Layer', NetStr) = 1) Or (Pos('Signal', NetStr) > 0) Then
                        Inc(SigLayers);
                    If NetStr <> '' Then
                    Begin
                        If LayerStr <> '' Then LayerStr := LayerStr + '","';
                        LayerStr := LayerStr + SafeStr(NetStr);
                    End;
                    LObj := Stack.NextLayer(LObj);
                End;
            End;
        Except End;

        SL.Add('{');
        SL.Add('  "geometry_source": "AD26_PCBSERVER_NATIVE_V2",');
        SL.Add('  "pcbdoc_path": "' + JsonEsc(PcbDocPath) + '",');
        SL.Add('  "copper_layer_count": ' + IntToStr(SigLayers + PlaneLayers) + ',');
        SL.Add('  "signal_layer_count": ' + IntToStr(SigLayers) + ',');
        SL.Add('  "plane_layer_count": ' + IntToStr(PlaneLayers) + ',');
        If LayerStr <> '' Then
            SL.Add('  "stack_layers": ["' + LayerStr + '"],')
        Else
            SL.Add('  "stack_layers": [],');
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
                HoleMM := 0;
                Try HoleMM := CoordToMMs(Pad.HoleSize); Except HoleMM := 0; End;
                If Not FirstPad Then SL.Add('    ,');
                FirstPad := False;
                SL.Add('    {"ref":"' + SafeStr(RefStr) + '","pad_name":"' + SafeStr(PadName)
                    + '","net":"' + SafeStr(NetStr) + '","x_mm":' + FloatToStr(X)
                    + ',"y_mm":' + FloatToStr(Y) + ',"size_x_mm":' + FloatToStr(SX)
                    + ',"size_y_mm":' + FloatToStr(SY) + ',"hole_mm":' + FloatToStr(HoleMM)
                    + ',"layer":"' + SafeStr(LayerStr)
                    + '","is_smd":' + LowerCase(BoolToStr(Pad.HoleSize = 0, True)) + '}');
                Obj := It.NextPCBObject;
            End;
        Finally
            Board.BoardIterator_Destroy(It);
        End;
        SL.Add('  ],');

        TrkCount := 0;
        SL.Add('  "tracks": [');
        FirstTrk := True;
        It := Board.BoardIterator_Create;
        Try
            It.AddFilter_ObjectSet(MkSet(eTrackObject));
            It.AddFilter_LayerSet(AllLayers);
            It.AddFilter_Method(eProcessAll);
            Obj := It.FirstPCBObject;
            While (Obj <> Nil) And (TrkCount < MaxTracks) Do
            Begin
                Trk := Obj;
                LayerStr := '';
                Try LayerStr := Layer2String(Trk.Layer); Except End;
                If IsCopperLayerStr(LayerStr) Then
                Begin
                    NetStr := '';
                    Try If Trk.Net <> Nil Then NetStr := Trk.Net.Name; Except End;
                    X1 := CoordToMMs(Trk.X1); Y1 := CoordToMMs(Trk.Y1);
                    X2 := CoordToMMs(Trk.X2); Y2 := CoordToMMs(Trk.Y2);
                    WMM := CoordToMMs(Trk.Width);
                    If Not FirstTrk Then SL.Add('    ,');
                    FirstTrk := False;
                    SL.Add('    {"net":"' + SafeStr(NetStr) + '","layer":"' + SafeStr(LayerStr)
                        + '","x1":' + FloatToStr(X1) + ',"y1":' + FloatToStr(Y1)
                        + ',"x2":' + FloatToStr(X2) + ',"y2":' + FloatToStr(Y2)
                        + ',"w":' + FloatToStr(WMM) + '}');
                    Inc(TrkCount);
                End;
                Obj := It.NextPCBObject;
            End;
        Finally
            Board.BoardIterator_Destroy(It);
        End;
        SL.Add('  ],');

        ViaCount := 0;
        SL.Add('  "vias": [');
        FirstVia := True;
        It := Board.BoardIterator_Create;
        Try
            It.AddFilter_ObjectSet(MkSet(eViaObject));
            It.AddFilter_LayerSet(AllLayers);
            It.AddFilter_Method(eProcessAll);
            Obj := It.FirstPCBObject;
            While (Obj <> Nil) And (ViaCount < MaxVias) Do
            Begin
                ViaObj := Obj;
                NetStr := ''; LowL := ''; HighL := '';
                Try If ViaObj.Net <> Nil Then NetStr := ViaObj.Net.Name; Except End;
                Try LowL := Layer2String(ViaObj.LowLayer); Except End;
                Try HighL := Layer2String(ViaObj.HighLayer); Except End;
                X := CoordToMMs(ViaObj.X); Y := CoordToMMs(ViaObj.Y);
                VSize := CoordToMMs(ViaObj.Size); VHole := CoordToMMs(ViaObj.HoleSize);
                If Not FirstVia Then SL.Add('    ,');
                FirstVia := False;
                SL.Add('    {"net":"' + SafeStr(NetStr) + '","x":' + FloatToStr(X)
                    + ',"y":' + FloatToStr(Y) + ',"size":' + FloatToStr(VSize)
                    + ',"hole":' + FloatToStr(VHole) + ',"l1":"' + SafeStr(LowL)
                    + '","l2":"' + SafeStr(HighL) + '"}');
                Inc(ViaCount);
                Obj := It.NextPCBObject;
            End;
        Finally
            Board.BoardIterator_Destroy(It);
        End;
        SL.Add('  ]');
        SL.Add('}');
        SL.SaveToFile(OutJsonPath);
        AppendLog(LogPath, 'PCB_GEOMETRY_V2_OK | layers=' + IntToStr(SigLayers + PlaneLayers)
            + ' tracks=' + IntToStr(TrkCount) + ' vias=' + IntToStr(ViaCount) + ' | ' + OutJsonPath);
    Finally
        If PcbDoc <> Nil Then Client.CloseDocument(PcbDoc);
        SL.Free;
    End;
End;

Function RotationToDegrees(R: TRotationBy90): Integer;
Begin
    Case R Of
        eRotate90: Result := 90;
        eRotate180: Result := 180;
        eRotate270: Result := 270;
    Else
        Result := 0;
    End;
End;

Procedure ExportSchGeometryV2(Prj: IProject; OutJsonPath: String; LogPath: String);
Var
    SL: TStringList;
    I, K, VCnt, WireCount, PinCount: Integer;
    WDoc: IDocument;
    SchDoc: ISch_Document;
    ServerDoc: IServerDocument;
    It, PinIt: ISch_Iterator;
    Obj, PinObj: ISch_GraphicalObject;
    Comp: ISch_Component;
    Pin: ISch_Pin;
    Port: ISch_Port;
    NetLabel: ISch_NetLabel;
    PowerObj: ISch_PowerObject;
    Wire: ISch_Wire;
    KindStr, RefStr, NameStr, TextStr, FileStr, PinDes, PinName, ElecStr: String;
    Loc, Pt: TLocation;
    BR: TCoordRect;
    FirstSheet, FirstSym, FirstPin, FirstPort, FirstLabel, FirstPower, FirstWire, FirstPt: Boolean;
    OpenedHere: Boolean;
    MinX, MinY, MaxX, MaxY: Double;
Begin
    SL := TStringList.Create;
    Try
        If SchServer = Nil Then
        Begin
            AppendLog(LogPath, 'SCH_GEOMETRY_ERR | SchServer Nil');
            Exit;
        End;
        SL.Add('{');
        SL.Add('  "project": "' + JsonEsc(Prj.DM_ProjectFullPath) + '",');
        SL.Add('  "geometry_source": "AD26_SCHSERVER_NATIVE_V2",');
        SL.Add('  "coordinate_units": "mm",');
        SL.Add('  "sheets": [');
        FirstSheet := True;
        For I := 0 To Prj.DM_LogicalDocumentCount - 1 Do
        Begin
            WDoc := Prj.DM_LogicalDocuments(I);
            If WDoc = Nil Then Continue;
            KindStr := '';
            Try KindStr := UpperCase(WDoc.DM_DocumentKind); Except KindStr := ''; End;
            If KindStr <> 'SCH' Then Continue;

            ServerDoc := Nil;
            OpenedHere := False;
            FileStr := WDoc.DM_FullPath;
            Try ServerDoc := Client.GetDocumentByPath(FileStr); Except ServerDoc := Nil; End;
            If ServerDoc = Nil Then
            Begin
                ServerDoc := Client.OpenDocument('SCH', FileStr);
                OpenedHere := ServerDoc <> Nil;
            End;
            If ServerDoc <> Nil Then
                Try Client.ShowDocument(ServerDoc); Except End;
            SchDoc := Nil;
            Try SchDoc := SchServer.GetSchDocumentByPath(FileStr); Except SchDoc := Nil; End;
            If SchDoc = Nil Then
            Begin
                AppendLog(LogPath, 'SCH_NATIVE_SKIP_NOT_LOADED | ' + FileStr);
                If OpenedHere Then Try Client.CloseDocument(ServerDoc); Except End;
                Continue;
            End;

            WireCount := 0; PinCount := 0;
            If Not FirstSheet Then SL.Add('    ,');
            FirstSheet := False;
            SL.Add('    {"file":"' + JsonEsc(FileStr) + '","symbols":[');
            FirstSym := True;
            It := SchDoc.SchIterator_Create;
            If It <> Nil Then
            Begin
                It.AddFilter_ObjectSet(MkSet(eSchComponent));
                Try
                    Obj := It.FirstSchObject;
                    While Obj <> Nil Do
                    Begin
                        Comp := Obj;
                        RefStr := '';
                        Try If Comp.Designator <> Nil Then RefStr := Comp.Designator.Text; Except End;
                        Loc := Comp.Location;
                        MinX := 0; MinY := 0; MaxX := 0; MaxY := 0;
                        Try
                            BR := Comp.BoundingRectangle;
                            MinX := CoordToMMs(BR.Left); MinY := CoordToMMs(BR.Bottom);
                            MaxX := CoordToMMs(BR.Right); MaxY := CoordToMMs(BR.Top);
                        Except End;
                        If Not FirstSym Then SL.Add('      ,');
                        FirstSym := False;
                        SL.Add('      {"ref":"' + JsonEsc(RefStr) + '","x":' + FloatToStr(CoordToMMs(Loc.X))
                            + ',"y":' + FloatToStr(CoordToMMs(Loc.Y)) + ',"orientation":' + IntToStr(RotationToDegrees(Comp.Orientation))
                            + ',"mirrored":' + LowerCase(BoolToStr(Comp.IsMirrored, True))
                            + ',"bbox_mm":[' + FloatToStr(MinX) + ',' + FloatToStr(MinY) + ',' + FloatToStr(MaxX) + ',' + FloatToStr(MaxY) + ']'
                            + ',"pins":[');
                        FirstPin := True;
                        Try
                            PinIt := Comp.SchIterator_Create;
                            If PinIt <> Nil Then
                            Begin
                                PinIt.AddFilter_ObjectSet(MkSet(ePin));
                                Try
                                    PinObj := PinIt.FirstSchObject;
                                    While PinObj <> Nil Do
                                    Begin
                                        Pin := PinObj;
                                        PinDes := ''; PinName := ''; ElecStr := '';
                                        Try PinDes := Pin.Designator; Except End;
                                        Try PinName := Pin.Name; Except End;
                                        Try ElecStr := IntToStr(Ord(Pin.Electrical)); Except ElecStr := ''; End;
                                        Pt := Pin.Location;
                                        If Not FirstPin Then SL.Add('        ,');
                                        FirstPin := False;
                                        SL.Add('        {"num":"' + JsonEsc(PinDes) + '","name":"' + JsonEsc(PinName)
                                            + '","elec":"' + ElecStr + '","x":' + FloatToStr(CoordToMMs(Pt.X))
                                            + ',"y":' + FloatToStr(CoordToMMs(Pt.Y)) + '}');
                                        Inc(PinCount);
                                        PinObj := PinIt.NextSchObject;
                                    End;
                                Finally
                                    Comp.SchIterator_Destroy(PinIt);
                                End;
                            End;
                        Except End;
                        SL.Add('      ]}');
                        Obj := It.NextSchObject;
                    End;
                Finally
                    SchDoc.SchIterator_Destroy(It);
                End;
            End;
            SL.Add('    ],"ports":[');
            FirstPort := True;
            It := SchDoc.SchIterator_Create;
            If It <> Nil Then
            Begin
                It.AddFilter_ObjectSet(MkSet(ePort));
                Try
                    Obj := It.FirstSchObject;
                    While Obj <> Nil Do
                    Begin
                        Port := Obj;
                        NameStr := ''; Try NameStr := Port.GetState_Name; Except End;
                        Loc := Port.Location;
                        If Not FirstPort Then SL.Add('      ,');
                        FirstPort := False;
                        SL.Add('      {"name":"' + JsonEsc(NameStr) + '","x":' + FloatToStr(CoordToMMs(Loc.X))
                            + ',"y":' + FloatToStr(CoordToMMs(Loc.Y)) + '}');
                        Obj := It.NextSchObject;
                    End;
                Finally
                    SchDoc.SchIterator_Destroy(It);
                End;
            End;
            SL.Add('    ],"net_labels":[');
            FirstLabel := True;
            It := SchDoc.SchIterator_Create;
            If It <> Nil Then
            Begin
                It.AddFilter_ObjectSet(MkSet(eNetlabel));
                Try
                    Obj := It.FirstSchObject;
                    While Obj <> Nil Do
                    Begin
                        NetLabel := Obj;
                        TextStr := ''; Try TextStr := NetLabel.Text; Except End;
                        Loc := NetLabel.Location;
                        If Not FirstLabel Then SL.Add('      ,');
                        FirstLabel := False;
                        SL.Add('      {"text":"' + JsonEsc(TextStr) + '","x":' + FloatToStr(CoordToMMs(Loc.X))
                            + ',"y":' + FloatToStr(CoordToMMs(Loc.Y)) + '}');
                        Obj := It.NextSchObject;
                    End;
                Finally
                    SchDoc.SchIterator_Destroy(It);
                End;
            End;
            SL.Add('    ],"power_objects":[');
            FirstPower := True;
            It := SchDoc.SchIterator_Create;
            If It <> Nil Then
            Begin
                It.AddFilter_ObjectSet(MkSet(ePowerObject));
                Try
                    Obj := It.FirstSchObject;
                    While Obj <> Nil Do
                    Begin
                        PowerObj := Obj;
                        TextStr := ''; Try TextStr := PowerObj.Text; Except End;
                        Loc := PowerObj.Location;
                        If Not FirstPower Then SL.Add('      ,');
                        FirstPower := False;
                        SL.Add('      {"text":"' + JsonEsc(TextStr) + '","x":' + FloatToStr(CoordToMMs(Loc.X))
                            + ',"y":' + FloatToStr(CoordToMMs(Loc.Y)) + '}');
                        Obj := It.NextSchObject;
                    End;
                Finally
                    SchDoc.SchIterator_Destroy(It);
                End;
            End;
            SL.Add('    ],"wires":[');
            FirstWire := True;
            It := SchDoc.SchIterator_Create;
            If It <> Nil Then
            Begin
                It.AddFilter_ObjectSet(MkSet(eWire));
                Try
                    Obj := It.FirstSchObject;
                    While Obj <> Nil Do
                    Begin
                        Wire := Obj;
                        VCnt := 0;
                        Try VCnt := Wire.VerticesCount; Except VCnt := 0; End;
                        If VCnt > 0 Then
                        Begin
                            If Not FirstWire Then SL.Add('      ,');
                            FirstWire := False;
                            TextStr := '      {"pts":[';
                            FirstPt := True;
                            For K := 1 To VCnt Do
                            Begin
                                Try
                                    Pt := Wire.Vertex[K];
                                    If Not FirstPt Then TextStr := TextStr + ',';
                                    FirstPt := False;
                                    TextStr := TextStr + '[' + FloatToStr(CoordToMMs(Pt.X)) + ',' + FloatToStr(CoordToMMs(Pt.Y)) + ']';
                                Except End;
                            End;
                            TextStr := TextStr + ']}';
                            SL.Add(TextStr);
                            Inc(WireCount);
                        End;
                        Obj := It.NextSchObject;
                    End;
                Finally
                    SchDoc.SchIterator_Destroy(It);
                End;
            End;
            SL.Add('    ]}');
            If OpenedHere Then Try Client.CloseDocument(ServerDoc); Except End;
            AppendLog(LogPath, 'SCH_NATIVE_SHEET_V2_OK | pins=' + IntToStr(PinCount) + ' wires=' + IntToStr(WireCount) + ' | ' + FileStr);
        End;
        SL.Add('  ]');
        SL.Add('}');
        SL.SaveToFile(OutJsonPath);
        AppendLog(LogPath, 'SCH_GEOMETRY_V2_OK | ' + OutJsonPath);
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
                Prj := WS.DM_OpenProject(PrjPath, True);
                If Prj = Nil Then
                Begin
                    AppendLog(LogPath, 'JOB_ERR_OPEN | ' + PrjPath);
                    Continue;
                End;

                AppendLog(LogPath, 'JOB_COMPILE');
                Prj.DM_Compile;
                OutDir := ExtractFilePath(OutIrPath);
                PcbGeoPath := OutDir + 'ad26_pcb_geometry.json';
                SchGeoPath := OutDir + 'ad26_sch_geometry.json';
                AppendLog(LogPath, 'JOB_IR_BEGIN | docs=' + IntToStr(Prj.DM_LogicalDocumentCount));
                ExportCompiledIR(Prj, OutIrPath, LogPath);
                AppendLog(LogPath, 'JOB_IR_OK | ' + OutIrPath);
                AppendLog(LogPath, 'JOB_SCH_GEOMETRY_START | ' + SchGeoPath);
                ExportSchGeometryV2(Prj, SchGeoPath, LogPath);
                AppendLog(LogPath, 'JOB_SCH_GEOMETRY_END | ' + SchGeoPath);
                AppendLog(LogPath, 'JOB_GEOM_START | ' + PcbDocPath);
                If PcbDocPath <> '' Then
                    ExportPcbGeometryV2(PcbDocPath, PcbGeoPath, LogPath)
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
                    AppendLog(LogPath, 'JOB_ERR_OUTJOB | ' + JobOutJob);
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
    ExportPcbGeometryV2(P, 'e:\rwkk\tools\pcb-rag-judge-lab\altium_flagships\exports\odrive_v3\ad26_pcb_geometry.json', 'e:\rwkk\tools\pcb-rag-judge-lab\tools_ad26\batch_run.log');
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

Procedure RunSchGeometrySmoke;
Var
    WS: IWorkspace;
    Prj: IProject;
    P: String;
Begin
    P := 'e:\\rwkk\\tools\\pcb-rag-judge-lab\\altium_flagships\\repos\\google-coral-baseboard-src\\antmicro-google-coral-baseboard-1958e55\\google-coral-baseboard.PrjPcb';
    AppendLog('e:\\rwkk\\tools\\pcb-rag-judge-lab\\tools_ad26\\batch_run.log', 'SCH_TEST_BEGIN');
    WS := GetWorkspace;
    Prj := WS.DM_OpenProject(P, True);
    Prj.DM_Compile;
    AppendLog('e:\\rwkk\\tools\\pcb-rag-judge-lab\\tools_ad26\\batch_run.log', 'SCH_TEST_CALL_EXPORT');
    ExportSchGeometryV2(Prj, 'e:\\rwkk\\tools\\pcb-rag-judge-lab\\altium_flagships\\exports\\google_coral_baseboard\\ad26_sch_geometry_native_test.json', 'e:\\rwkk\\tools\\pcb-rag-judge-lab\\tools_ad26\\batch_run.log');
    AppendLog('e:\\rwkk\\tools\\pcb-rag-judge-lab\\tools_ad26\\batch_run.log', 'SCH_TEST_RETURNED');
    RunProcess('Client:Terminate');
End;

Procedure RunSchBatchExport;
Var
    WS: IWorkspace;
    Prj: IProject;
    Jobs: TStringList;
    I, P1, P2, P3: Integer;
    Line, Rest, PrjPath, JobOutJob, OutIrPath, PcbDocPath, OutDir, SchGeoPath, LogPath: String;
Begin
    LogPath := 'e:\\rwkk\\tools\\pcb-rag-judge-lab\\tools_ad26\\batch_run.log';
    AppendLog(LogPath, 'SCH_BATCH_START');
    WS := GetWorkspace;
    Jobs := TStringList.Create;
    Try
        Jobs.LoadFromFile('e:\\rwkk\\tools\\pcb-rag-judge-lab\\tools_ad26\\batch_jobs.txt');
        For I := 0 To Jobs.Count - 1 Do
        Begin
            Line := Trim(Jobs[I]);
            If (Line = '') Or (Copy(Line, 1, 1) = '#') Then Continue;
            P1 := Pos('|', Line); If P1 <= 1 Then Continue;
            PrjPath := Trim(Copy(Line, 1, P1 - 1));
            Rest := Copy(Line, P1 + 1, Length(Line));
            P2 := Pos('|', Rest); If P2 <= 1 Then Continue;
            JobOutJob := Trim(Copy(Rest, 1, P2 - 1));
            Rest := Copy(Rest, P2 + 1, Length(Rest));
            P3 := Pos('|', Rest);
            If P3 > 0 Then OutIrPath := Trim(Copy(Rest, 1, P3 - 1)) Else OutIrPath := Trim(Rest);
            OutDir := ExtractFilePath(OutIrPath);
            SchGeoPath := OutDir + 'ad26_sch_geometry.json';
            AppendLog(LogPath, 'SCH_JOB_OPEN | ' + PrjPath);
            Try
                Prj := WS.DM_OpenProject(PrjPath, True);
                If Prj = Nil Then Begin AppendLog(LogPath, 'SCH_JOB_ERR_OPEN'); Continue; End;
                Prj.DM_Compile;
                AppendLog(LogPath, 'SCH_JOB_IR_BEGIN | ' + OutIrPath);
                ExportCompiledIR(Prj, OutIrPath, LogPath);
                AppendLog(LogPath, 'SCH_JOB_EXPORT | ' + SchGeoPath);
                ExportSchGeometryV2(Prj, SchGeoPath, LogPath);
                AppendLog(LogPath, 'SCH_JOB_DONE | ' + SchGeoPath);
            Except
                AppendLog(LogPath, 'SCH_JOB_EXCEPTION | ' + PrjPath);
            End;
        End;
    Finally
        Jobs.Free;
    End;
    AppendLog(LogPath, 'SCH_BATCH_DONE');
    ResetParameters;
    RunProcess('Client:Terminate');
End;
