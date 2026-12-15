C=======================================================================
C  DSSAT_CheckpointMod
C  Binary checkpoint/restart for HGS-DSSAT one-day-per-process coupling.
C  2025 AG/PS
C=======================================================================
      MODULE DSSAT_CheckpointMod
      USE ModuleDefs
      USE ModuleData
      IMPLICIT NONE
      SAVE

      CHARACTER*(*), PARAMETER :: CKPT_DIR = './data/ckpt/'
      CHARACTER*(*), PARAMETER :: CKPT_EXT = '.bin'
      INTEGER,       PARAMETER :: CKPT_LUN = 75

!     Authoritative current day-after-start (DAS) for the checkpoint
!     cycle, set by the driver (CSM) before propagating CHECKPT so that
!     all modules key their checkpoint files off the same DAS.
      INTEGER :: CKPT_CUR_DAS = 0

      CONTAINS

C----------------------------------------------------------------------
      FUNCTION CKPT_FileName(DAS_in, tag) RESULT(fname)
      INTEGER,       INTENT(IN) :: DAS_in
      CHARACTER*(*), INTENT(IN) :: tag
      CHARACTER*200 :: fname
      CHARACTER*4   :: das_str
      WRITE(das_str, '(I4.4)') DAS_in
      fname = TRIM(CKPT_DIR)//TRIM(das_str)//'_'//TRIM(tag)//CKPT_EXT
      END FUNCTION CKPT_FileName

C----------------------------------------------------------------------
      INTEGER FUNCTION CKPT_FindLastDAS()
!     Returns the highest DAS for which a META checkpoint exists.
!     Returns 0 if none found.
      INTEGER :: d
      CHARACTER*200 :: fname
      LOGICAL :: fexist

      CKPT_FindLastDAS = 0
      DO d = 1, 9999
        fname = CKPT_FileName(d, 'META')
        INQUIRE(FILE=TRIM(fname), EXIST=fexist)
        IF (fexist) THEN
          CKPT_FindLastDAS = d
        ELSE
          EXIT
        ENDIF
      ENDDO
      END FUNCTION CKPT_FindLastDAS

C----------------------------------------------------------------------
      LOGICAL FUNCTION CKPT_Exists()
!     Returns .TRUE. if at least one META checkpoint file exists.
      CHARACTER*200 :: fname
      LOGICAL :: fexist
      fname = CKPT_FileName(1, 'META')
      INQUIRE(FILE=TRIM(fname), EXIST=fexist)
      CKPT_Exists = fexist
      END FUNCTION CKPT_Exists

C----------------------------------------------------------------------
      LOGICAL FUNCTION HGS_CouplingActive()
!     Returns .TRUE. if the HGS coupling flag file exists.
!     Create './data/HGS_COUPLING' to enable checkpoint mode.
      LOGICAL :: fexist
      INQUIRE(FILE='./data/HGS_COUPLING', EXIST=fexist)
      HGS_CouplingActive = fexist
      END FUNCTION HGS_CouplingActive

C----------------------------------------------------------------------
      LOGICAL FUNCTION HGS_LastDay()
!     Returns .TRUE. if the HGS final-day flag file exists.  The Python
!     controller creates './data/HGS_LASTDAY' before the LAST coupled
!     DSSAT invocation so that day falls through to SEASEND/ENDRUN and
!     writes the season-summary outputs instead of STOPping.
      LOGICAL :: fexist
      INQUIRE(FILE='./data/HGS_LASTDAY', EXIST=fexist)
      HGS_LastDay = fexist
      END FUNCTION HGS_LastDay

C----------------------------------------------------------------------
      LOGICAL FUNCTION CKPT_IS_RESTART()
!     TRUE when this process is an HGS checkpoint-restart (a META
!     checkpoint already exists AND coupling is active).  On the fresh
!     day-0 process no META exists yet, so this is FALSE and the normal
!     SEASINIT file-open path runs.  On every later one-day process it
!     is TRUE, so daily-output routines must reopen their .OUT files in
!     append mode (SEASINIT, which normally opens them, is skipped).
      CKPT_IS_RESTART = HGS_CouplingActive() .AND. CKPT_Exists()
      END FUNCTION CKPT_IS_RESTART

C----------------------------------------------------------------------
      SUBROUTINE CKPT_ReopenDaily(LUNKEY, FILEOUT, LUN, REOPENED)
!     Reopen an existing daily .OUT file in append mode on a restart
!     process so the OUTPUT phase keeps appending instead of writing to
!     an unconnected unit.  Call once at the top of a routine's OUTPUT
!     section.  Does nothing on the fresh day-0 process or when already
!     reopened this process.
!       LUNKEY   GETLUN registry key for this file (same key as SEASINIT)
!       FILEOUT  output file name (e.g. 'SoilWat.OUT')
!       LUN      returned connected unit (only set when a reopen occurs)
!       REOPENED caller-owned SAVE'd guard, initialized .FALSE.
      CHARACTER*(*), INTENT(IN)    :: LUNKEY, FILEOUT
      INTEGER,       INTENT(INOUT) :: LUN
      LOGICAL,       INTENT(INOUT) :: REOPENED
      LOGICAL :: isopen, fexist
      INTEGER :: ios
      EXTERNAL GETLUN

      IF (REOPENED) RETURN
      IF (.NOT. CKPT_IS_RESTART()) RETURN

      CALL GETLUN(LUNKEY, LUN)
      INQUIRE(UNIT=LUN, OPENED=isopen)
      IF (.NOT. isopen) THEN
        INQUIRE(FILE=TRIM(FILEOUT), EXIST=fexist)
        IF (fexist) THEN
          OPEN(UNIT=LUN, FILE=TRIM(FILEOUT), STATUS='OLD',
     &         POSITION='APPEND', ACTION='WRITE', IOSTAT=ios)
        ELSE
          OPEN(UNIT=LUN, FILE=TRIM(FILEOUT), STATUS='NEW',
     &         ACTION='WRITE', IOSTAT=ios)
        ENDIF
        IF (ios /= 0) THEN
          PRINT *, '[CKPT] WARNING: cannot reopen ', TRIM(FILEOUT),
     &             ' IOSTAT=', ios
        ENDIF
      ENDIF
      REOPENED = .TRUE.
      END SUBROUTINE CKPT_ReopenDaily

C----------------------------------------------------------------------
      SUBROUTINE CKPT_SaveMeta(CONTROL, ISWITCH,
     &    YRPLT, MDATE, YREND, MULTI, ENDYRS, REPNO, RUN)
      TYPE(ControlType), INTENT(IN) :: CONTROL
      TYPE(SwitchType),  INTENT(IN) :: ISWITCH
      INTEGER, INTENT(IN) :: YRPLT, MDATE, YREND
      INTEGER, INTENT(IN) :: MULTI, ENDYRS, REPNO, RUN
      CHARACTER*200 :: fname
      INTEGER :: cios

      fname = CKPT_FileName(CONTROL%DAS, 'META')
      OPEN(CKPT_LUN, FILE=TRIM(fname), FORM='UNFORMATTED',
     &     STATUS='REPLACE', ACTION='WRITE', IOSTAT=cios)
      IF (cios /= 0) THEN
        PRINT *, '[CKPT] ERROR writing META: ', TRIM(fname)
        RETURN
      ENDIF
      WRITE(CKPT_LUN) CONTROL
      WRITE(CKPT_LUN) ISWITCH
      WRITE(CKPT_LUN) SAVE_data
      WRITE(CKPT_LUN) YRPLT, MDATE, YREND
      WRITE(CKPT_LUN) MULTI, ENDYRS, REPNO, RUN
      CLOSE(CKPT_LUN)
      WRITE(*,'(A,I4,A)') '[CKPT] Saved META DAS=',
     &    CONTROL%DAS, '. Process will exit.'
      END SUBROUTINE CKPT_SaveMeta

C----------------------------------------------------------------------
      SUBROUTINE CKPT_LoadMeta(CONTROL, ISWITCH,
     &    YRPLT, MDATE, YREND, MULTI, ENDYRS, REPNO, RUN)
      TYPE(ControlType), INTENT(OUT) :: CONTROL
      TYPE(SwitchType),  INTENT(OUT) :: ISWITCH
      INTEGER, INTENT(OUT) :: YRPLT, MDATE, YREND
      INTEGER, INTENT(OUT) :: MULTI, ENDYRS, REPNO, RUN
      CHARACTER*200 :: fname
      INTEGER :: cios, das_in

      das_in = CKPT_FindLastDAS()
      IF (das_in < 1) THEN
        PRINT *, '[CKPT] ERROR: No META checkpoint found.'
        STOP
      ENDIF
      fname = CKPT_FileName(das_in, 'META')
      OPEN(CKPT_LUN, FILE=TRIM(fname), FORM='UNFORMATTED',
     &     STATUS='OLD', ACTION='READ', IOSTAT=cios)
      IF (cios /= 0) THEN
        PRINT *, '[CKPT] ERROR reading META: ', TRIM(fname)
        STOP
      ENDIF
      READ(CKPT_LUN) CONTROL
      READ(CKPT_LUN) ISWITCH
      READ(CKPT_LUN) SAVE_data
      READ(CKPT_LUN) YRPLT, MDATE, YREND
      READ(CKPT_LUN) MULTI, ENDYRS, REPNO, RUN
      CLOSE(CKPT_LUN)
      WRITE(*,'(A,I4)') '[CKPT] META restored from DAS=', das_in
      END SUBROUTINE CKPT_LoadMeta

C----------------------------------------------------------------------
      SUBROUTINE CKPT_WriteWATBAL(DAS,
     &    SW, CRAIN, TDRAIN, TRUNOF, TSW, TSWINI,
     &    SNOW, DRAIN, WINF, DLAYR_YEST,
     &    ActWTD, MgmtWTD, netLatFlow, WTDEP,
     &    ISWWAT, MEINF, MESEV, MEEVP,
     &    SWDELTS, SWDELTU, SWDELTT, SWDELTL, SWDELTW,
     &    DRN, UPFLOW, TDFC, TDFD, TDLNO)
      INTEGER,            INTENT(IN) :: DAS, TDLNO
      REAL, DIMENSION(NL),INTENT(IN) :: SW, DLAYR_YEST
      REAL, DIMENSION(NL),INTENT(IN) :: SWDELTS, SWDELTU
      REAL, DIMENSION(NL),INTENT(IN) :: SWDELTT, SWDELTL, SWDELTW
      REAL, DIMENSION(NL),INTENT(IN) :: DRN, UPFLOW
      REAL,               INTENT(IN) :: CRAIN, TDRAIN, TRUNOF
      REAL,               INTENT(IN) :: TSW, TSWINI
      REAL,               INTENT(IN) :: SNOW, DRAIN, WINF
      REAL,               INTENT(IN) :: ActWTD, MgmtWTD
      REAL,               INTENT(IN) :: netLatFlow, WTDEP, TDFC, TDFD
      CHARACTER*1,        INTENT(IN) :: ISWWAT, MEINF, MESEV, MEEVP
      CHARACTER*200 :: fname
      INTEGER :: cios

      fname = CKPT_FileName(DAS, 'WATBAL')
      OPEN(CKPT_LUN, FILE=TRIM(fname), FORM='UNFORMATTED',
     &     STATUS='REPLACE', ACTION='WRITE', IOSTAT=cios)
      IF (cios /= 0) THEN
        PRINT *, '[CKPT] ERROR writing WATBAL: ', TRIM(fname)
        RETURN
      ENDIF
      WRITE(CKPT_LUN) SW, CRAIN, TDRAIN, TRUNOF, TSW, TSWINI
      WRITE(CKPT_LUN) SNOW, DRAIN, WINF, DLAYR_YEST
      WRITE(CKPT_LUN) ActWTD, MgmtWTD, netLatFlow, WTDEP
      WRITE(CKPT_LUN) ISWWAT, MEINF, MESEV, MEEVP
      WRITE(CKPT_LUN) SWDELTS, SWDELTU, SWDELTT, SWDELTL, SWDELTW
      WRITE(CKPT_LUN) DRN, UPFLOW, TDFC, TDFD, TDLNO
      CLOSE(CKPT_LUN)
      WRITE(*,'(A,I4)') '[CKPT] Saved WATBAL DAS=', DAS
      END SUBROUTINE CKPT_WriteWATBAL

C----------------------------------------------------------------------
      SUBROUTINE CKPT_ReadWATBAL(
     &    SW, CRAIN, TDRAIN, TRUNOF, TSW, TSWINI,
     &    SNOW, DRAIN, WINF, DLAYR_YEST,
     &    ActWTD, MgmtWTD, netLatFlow, WTDEP,
     &    ISWWAT, MEINF, MESEV, MEEVP,
     &    SWDELTS, SWDELTU, SWDELTT, SWDELTL, SWDELTW,
     &    DRN, UPFLOW, TDFC, TDFD, TDLNO)
      REAL, DIMENSION(NL),INTENT(OUT) :: SW, DLAYR_YEST
      REAL, DIMENSION(NL),INTENT(OUT) :: SWDELTS, SWDELTU
      REAL, DIMENSION(NL),INTENT(OUT) :: SWDELTT, SWDELTL, SWDELTW
      REAL, DIMENSION(NL),INTENT(OUT) :: DRN, UPFLOW
      REAL,               INTENT(OUT) :: CRAIN, TDRAIN, TRUNOF
      REAL,               INTENT(OUT) :: TSW, TSWINI
      REAL,               INTENT(OUT) :: SNOW, DRAIN, WINF
      REAL,               INTENT(OUT) :: ActWTD, MgmtWTD
      REAL,               INTENT(OUT) :: netLatFlow, WTDEP, TDFC, TDFD
      CHARACTER*1,        INTENT(OUT) :: ISWWAT, MEINF, MESEV, MEEVP
      INTEGER,            INTENT(OUT) :: TDLNO
      CHARACTER*200 :: fname
      INTEGER :: cios, das_in

      das_in = CKPT_FindLastDAS()
      fname = CKPT_FileName(das_in, 'WATBAL')
      OPEN(CKPT_LUN, FILE=TRIM(fname), FORM='UNFORMATTED',
     &     STATUS='OLD', ACTION='READ', IOSTAT=cios)
      IF (cios /= 0) THEN
        PRINT *, '[CKPT] ERROR reading WATBAL: ', TRIM(fname)
        STOP
      ENDIF
      READ(CKPT_LUN) SW, CRAIN, TDRAIN, TRUNOF, TSW, TSWINI
      READ(CKPT_LUN) SNOW, DRAIN, WINF, DLAYR_YEST
      READ(CKPT_LUN) ActWTD, MgmtWTD, netLatFlow, WTDEP
      READ(CKPT_LUN) ISWWAT, MEINF, MESEV, MEEVP
      READ(CKPT_LUN) SWDELTS, SWDELTU, SWDELTT, SWDELTL, SWDELTW
      READ(CKPT_LUN) DRN, UPFLOW, TDFC, TDFD, TDLNO
      CLOSE(CKPT_LUN)
      WRITE(*,'(A,I4)') '[CKPT] Restored WATBAL from DAS=', das_in
      END SUBROUTINE CKPT_ReadWATBAL

C----------------------------------------------------------------------
      SUBROUTINE CKPT_WriteReals(DAS, tag, vals, n)
!     Generic helper: persist an array of N REAL values to a tagged
!     checkpoint file.  Used by the seasonal balance-report routines
!     (WBAL, SoilNiBal, SoilNoPoBal, SoilNBalSum) to carry their
!     season-start references and cumulative accumulators across the
!     one-day-per-process restart cycle.  These quantities are SAVE'd
!     inside the reporting routine and are otherwise reset to 0 on every
!     restart process because SEASINIT (where they are set) is skipped.
      INTEGER,       INTENT(IN) :: DAS, n
      CHARACTER*(*), INTENT(IN) :: tag
      REAL,          INTENT(IN) :: vals(n)
      CHARACTER*200 :: fname
      INTEGER :: cios
      fname = CKPT_FileName(DAS, tag)
      OPEN(CKPT_LUN, FILE=TRIM(fname), FORM='UNFORMATTED',
     &     STATUS='REPLACE', ACTION='WRITE', IOSTAT=cios)
      IF (cios /= 0) THEN
        PRINT *, '[CKPT] ERROR writing ', TRIM(tag), ': ', TRIM(fname)
        RETURN
      ENDIF
      WRITE(CKPT_LUN) n
      WRITE(CKPT_LUN) vals
      CLOSE(CKPT_LUN)
      END SUBROUTINE CKPT_WriteReals

C----------------------------------------------------------------------
      SUBROUTINE CKPT_ReadReals(tag, vals, n, ok)
!     Generic helper: restore an array of N REAL values from a tagged
!     checkpoint file written by CKPT_WriteReals at the last checkpoint
!     DAS.  ok=.FALSE. (and vals left unchanged) if the file is missing
!     or the stored length differs.
      INTEGER,       INTENT(IN)    :: n
      CHARACTER*(*), INTENT(IN)    :: tag
      REAL,          INTENT(INOUT) :: vals(n)
      LOGICAL,       INTENT(OUT)   :: ok
      CHARACTER*200 :: fname
      INTEGER :: cios, das_in, nstored
      LOGICAL :: fexist
      ok = .FALSE.
      das_in = CKPT_FindLastDAS()
      fname = CKPT_FileName(das_in, tag)
      INQUIRE(FILE=TRIM(fname), EXIST=fexist)
      IF (.NOT. fexist) RETURN
      OPEN(CKPT_LUN, FILE=TRIM(fname), FORM='UNFORMATTED',
     &     STATUS='OLD', ACTION='READ', IOSTAT=cios)
      IF (cios /= 0) RETURN
      READ(CKPT_LUN, IOSTAT=cios) nstored
      IF (cios /= 0 .OR. nstored /= n) THEN
        CLOSE(CKPT_LUN)
        RETURN
      ENDIF
      READ(CKPT_LUN, IOSTAT=cios) vals
      CLOSE(CKPT_LUN)
      IF (cios == 0) ok = .TRUE.
      END SUBROUTINE CKPT_ReadReals

C----------------------------------------------------------------------
      SUBROUTINE CKPT_ReadRealsAt(DAS, tag, vals, n, ok)
!     Like CKPT_ReadReals, but reads from a tagged checkpoint file
!     written at a SPECIFIC DAS rather than the last checkpoint DAS.
!     Used for season-constant references (e.g. SoilNBalSum State_init)
!     that are written once at season start (DAS=0) and consumed at the
!     final-day SEASEND, when no per-day file for that tag exists.
      INTEGER,       INTENT(IN)    :: DAS, n
      CHARACTER*(*), INTENT(IN)    :: tag
      REAL,          INTENT(INOUT) :: vals(n)
      LOGICAL,       INTENT(OUT)   :: ok
      CHARACTER*200 :: fname
      INTEGER :: cios, nstored
      LOGICAL :: fexist
      ok = .FALSE.
      fname = CKPT_FileName(DAS, tag)
      INQUIRE(FILE=TRIM(fname), EXIST=fexist)
      IF (.NOT. fexist) RETURN
      OPEN(CKPT_LUN, FILE=TRIM(fname), FORM='UNFORMATTED',
     &     STATUS='OLD', ACTION='READ', IOSTAT=cios)
      IF (cios /= 0) RETURN
      READ(CKPT_LUN, IOSTAT=cios) nstored
      IF (cios /= 0 .OR. nstored /= n) THEN
        CLOSE(CKPT_LUN)
        RETURN
      ENDIF
      READ(CKPT_LUN, IOSTAT=cios) vals
      CLOSE(CKPT_LUN)
      IF (cios == 0) ok = .TRUE.
      END SUBROUTINE CKPT_ReadRealsAt

C----------------------------------------------------------------------
      SUBROUTINE CKPT_SaveControlFile(CONTROL, ISWITCH,
     &    YRPLT, MDATE, YREND)
!     Writes a small human-readable summary of the current CONTROL
!     state. This file is informational only; restart relies on the
!     binary META checkpoint written by CKPT_SaveMeta.
      TYPE(ControlType), INTENT(IN) :: CONTROL
      TYPE(SwitchType),  INTENT(IN) :: ISWITCH
      INTEGER, INTENT(IN) :: YRPLT, MDATE, YREND
      CHARACTER*200 :: fname
      INTEGER :: cios, DAS

      DAS = CONTROL%DAS
      fname = CKPT_FileName(DAS, 'CTRL')

      OPEN(CKPT_LUN, FILE=TRIM(fname), FORM='FORMATTED',
     &     STATUS='REPLACE', ACTION='WRITE', IOSTAT=cios)
      IF (cios /= 0) THEN
        PRINT *, '[CKPT] ERROR writing control file: ', TRIM(fname)
        RETURN
      ENDIF

      WRITE(CKPT_LUN,'(A,I6)') 'DAS    = ', CONTROL%DAS
      WRITE(CKPT_LUN,'(A,I8)') 'YRDOY  = ', CONTROL%YRDOY
      WRITE(CKPT_LUN,'(A,I8)') 'YRSIM  = ', CONTROL%YRSIM
      WRITE(CKPT_LUN,'(A,I6)') 'NYRS   = ', CONTROL%NYRS
      WRITE(CKPT_LUN,'(A,I6)') 'RUN    = ', CONTROL%RUN
      WRITE(CKPT_LUN,'(A,A)')  'CROP   = ', TRIM(CONTROL%CROP)
      WRITE(CKPT_LUN,'(A,A)')  'MODEL  = ', TRIM(CONTROL%MODEL)
      WRITE(CKPT_LUN,'(A,A)')  'FILEX  = ', TRIM(CONTROL%FILEX)
      WRITE(CKPT_LUN,'(A,A)')  'FILEIO = ', TRIM(CONTROL%FILEIO)
      WRITE(CKPT_LUN,'(A,I8)') 'YRPLT  = ', YRPLT
      WRITE(CKPT_LUN,'(A,I8)') 'MDATE  = ', MDATE
      WRITE(CKPT_LUN,'(A,I8)') 'YREND  = ', YREND

      CLOSE(CKPT_LUN)
      WRITE(*,'(A,I4)')
     &    '[CKPT] Saved control summary for DAS=', DAS
      END SUBROUTINE CKPT_SaveControlFile
      
      
C----------------------------------------------------------------------
      SUBROUTINE CKPT_EnsureDirs()
!     Verifies that ./data/ and ./data/ckpt/ are accessible.
!     Directories must be created externally (Python controller).
!     EXECUTE_COMMAND_LINE is NOT used � it crashes under subprocess.
      IMPLICIT NONE
      INTEGER :: unitn, ios

!     Test ./data/ by attempting to open a probe file
      OPEN(NEWUNIT=unitn, FILE='./data/.ckpt_probe',
     &     STATUS='REPLACE', ACTION='WRITE', IOSTAT=ios)
      IF (ios /= 0) THEN
        PRINT *, '[CKPT] WARNING: ./data/ not accessible (IOSTAT=',
     &           ios, '). Create it before running.'
      ELSE
        CLOSE(unitn, STATUS='DELETE')
      END IF

!     Test ./data/ckpt/
      OPEN(NEWUNIT=unitn, FILE='./data/ckpt/.ckpt_probe',
     &     STATUS='REPLACE', ACTION='WRITE', IOSTAT=ios)
      IF (ios /= 0) THEN
        PRINT *, '[CKPT] WARNING: ./data/ckpt/ not accessible (IOSTAT=',
     &           ios, '). Create it before running.'
      ELSE
        CLOSE(unitn, STATUS='DELETE')
      END IF

      END SUBROUTINE CKPT_EnsureDirs

C----------------------------------------------------------------------
      SUBROUTINE CKPT_CreateCouplingFlag()
!     Creates ./data/HGS_COUPLING flag if not already present.
      IMPLICIT NONE
      INTEGER :: unitn, ios
      LOGICAL :: fexist

      INQUIRE(FILE='./data/HGS_COUPLING', EXIST=fexist)
      IF (.NOT. fexist) THEN
        OPEN(NEWUNIT=unitn, FILE='./data/HGS_COUPLING',
     &       STATUS='REPLACE', ACTION='WRITE', IOSTAT=ios)
        IF (ios == 0) THEN
          WRITE(unitn,'(A)') 'HGS coupling enabled'
          CLOSE(unitn)
          PRINT *, '[CKPT] Created ./data/HGS_COUPLING flag.'
        ELSE
          PRINT *, '[CKPT] WARNING: cannot create HGS_COUPLING,',
     &             ' IOSTAT=', ios
        END IF
      END IF

      END SUBROUTINE CKPT_CreateCouplingFlag
      
      END MODULE DSSAT_CheckpointMod