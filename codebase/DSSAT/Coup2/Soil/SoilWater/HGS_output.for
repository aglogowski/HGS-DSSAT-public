C=======================================================================
C  HGS_output � reading from HGS and transforming to DSSAT variables.
C  REVISION HISTORY
C  02/19/2025 AG and PS
C  Called by: WATBAL
C=======================================================================

C----------------------------------------------------------------------
    
C----------------------------------------------------------------------
      SUBROUTINE write_to_file(data, filename)
!     Appends exactly ONE physical line per call:
!       column 1�6  : integer day counter
!       columns 7+  : NL real values in F13.5 (fixed-point) format
!     Using an internal character buffer prevents Intel Fortran's
!     list-directed WRITE(*) from wrapping 20 values across 5 lines.
      USE ModuleDefs
      IMPLICIT NONE
      REAL,             INTENT(IN) :: data(NL)
      CHARACTER(LEN=*), INTENT(IN) :: filename

      CHARACTER(LEN=256)  :: full_filename
      CHARACTER(LEN=1024) :: out_line   ! 6 + 20*(1+14) = 306 chars max
      CHARACTER(LEN=512)  :: line       ! read buffer for day-counter scan
      INTEGER :: unit_read, unit_write, ios, i
      INTEGER :: day_counter, last_day
      LOGICAL :: file_exists

      full_filename = './data/' // TRIM(filename) // '.txt'
      INQUIRE(FILE=TRIM(full_filename), EXIST=file_exists)

!     Determine next day counter by scanning last line of existing file
      IF (file_exists) THEN
        last_day = 0
        OPEN(NEWUNIT=unit_read, FILE=TRIM(full_filename),
     &       STATUS='OLD', ACTION='READ', IOSTAT=ios)
        IF (ios /= 0) THEN
          PRINT *, '[HGS] write_to_file: cannot open ',
     &             TRIM(full_filename)
          RETURN
        END IF
        DO
          READ(unit_read, '(A)', IOSTAT=ios) line
          IF (ios /= 0) EXIT
          READ(line, *, IOSTAT=ios) day_counter
          IF (ios == 0) last_day = day_counter
        END DO
        CLOSE(unit_read)
        day_counter = last_day + 1
      ELSE
        day_counter = 1
      END IF

!     Open for append
      OPEN(NEWUNIT=unit_write, FILE=TRIM(full_filename),
     &     STATUS='UNKNOWN', ACTION='WRITE',
     &     POSITION='APPEND', IOSTAT=ios)
      IF (ios /= 0) THEN
        PRINT *, '[HGS] write_to_file: cannot append ',
     &           TRIM(full_filename)
        RETURN
      END IF

!     One-time header row (only for ET_TRACK, only when file is new).
!     Column names match the ETDIAG(1:17) packing done in SPAM.for.
!     'DAY' in column 1 is non-numeric, so the day-counter scan above
!     skips it (READ(...,*) day_counter fails) - it never corrupts counting.
      IF (.NOT. file_exists .AND. TRIM(filename) == 'ET_TRACK') THEN
        WRITE(out_line, '(A6, *(1X, A13))')
     &      'DAY',
     &      'EO', 'EOP', 'EOS', 'EP', 'ES', 'TRWUP', 'TRWU',
     &      'XHLAI', 'RWUMX', 'EORATIO', 'PORMIN', 'SUMUH2O',
     &      'SWDELTX1', 'XLAI', 'KSEVAP', 'KTRANS', 'SUMRLV'
        WRITE(unit_write, '(A)') TRIM(out_line)
      END IF

!     Internal write ? single physical line, no list-directed wrapping
!     Fixed-point (no scientific notation) for easy visual comparison.
      WRITE(out_line, '(I6, *(1X, F13.5))')
     &      day_counter, (data(i), i = 1, NL)
      WRITE(unit_write, '(A)') TRIM(out_line)

      CLOSE(unit_write)
      END SUBROUTINE write_to_file

C----------------------------------------------------------------------
      SUBROUTINE hgs_data(DAS, SW, DLAYR, NLAYR, SWDELTS, DRN, DRAIN,
     &                    SURF_IN, HGS_IRR, HGS_RAIN)
      USE ModuleDefs
      IMPLICIT NONE
      EXTERNAL SLEEP, WRITE_TO_FILE

      INTEGER, INTENT(IN)               :: DAS, NLAYR
      REAL, DIMENSION(NL), INTENT(IN)   :: SW, DLAYR
      REAL, DIMENSION(NL), INTENT(INOUT):: SWDELTS, DRN
      REAL,                INTENT(OUT)  :: DRAIN
      REAL,                INTENT(OUT)  :: SURF_IN
      REAL,                INTENT(OUT)  :: HGS_IRR, HGS_RAIN

!     Named constants � declare type BEFORE PARAMETER
      INTEGER, PARAMETER :: MAX_WAIT_ITER = 3600
      INTEGER, PARAMETER :: SLEEP_SECS    = 1

      INTEGER :: ios, iunit, wait_count, DAS_tmp, i
      CHARACTER(LEN=256) :: full_path, das_str
      REAL, DIMENSION(12) :: DRN_HGS
      LOGICAL :: file_exists

!     Build file path for previous day's HGS output (DAS-1)
      DAS_tmp = DAS - 1
      WRITE(das_str, '(I0)') DAS_tmp
      full_path = './data/DRN_nodal_' // TRIM(das_str) // '.inp'
      PRINT *, '[HGS] Waiting for: ', TRIM(full_path)

!     Poll for file existence
      wait_count = 0
      DO
        INQUIRE(FILE=TRIM(full_path), EXIST=file_exists)
        IF (file_exists) EXIT
        wait_count = wait_count + 1
        IF (wait_count > MAX_WAIT_ITER) THEN
          PRINT *, '[HGS] TIMEOUT waiting for: ', TRIM(full_path)
          STOP
        END IF
        CALL SLEEP(1)
      END DO
      PRINT *, '[HGS] File ready: ', TRIM(full_path)

!     Open and read 12 HGS nodal values robustly
!     (10 cascade values + slots 11-12 = irrigation / rain components
!      of DRN_HGS(1); older files carry zeros there)
      OPEN(NEWUNIT=iunit, FILE=TRIM(full_path),
     &     STATUS='OLD', ACTION='READ', IOSTAT=ios)
      IF (ios /= 0) THEN
        PRINT *, '[HGS] ERROR opening HGS file: ', TRIM(full_path)
        STOP
      END IF
      DO
        READ(iunit,*,IOSTAT=ios) (DRN_HGS(i), i = 1, 12)
        IF (ios == 0) EXIT
        REWIND(iunit)
        CALL SLEEP(1)
      END DO
      CLOSE(iunit)

!     Map HGS nodal fluxes to DSSAT layer fluxes
      IF (NLAYR >= 1) THEN
        SWDELTS(1) = (DRN_HGS(1) - DRN_HGS(2)) / DLAYR(1)
        DRN(1)     = DRN_HGS(2)
      END IF
      DO i = 2, MIN(NLAYR, 9)
        SWDELTS(i) = (DRN_HGS(i) - DRN_HGS(i+1)) / DLAYR(i)
        DRN(i)     = DRN_HGS(i+1)
      END DO
      IF (NLAYR > 10) THEN
        DO i = 10, NLAYR
          SWDELTS(i) = 0.0
          DRN(i)     = 0.0
        END DO
      END IF
!     Keep DRAIN in storage: bottom-of-profile flux from HGS (cm -> mm).
!     DRAIN is INTENT(OUT) and MUST be assigned, otherwise it is left
!     undefined for the saturation-conditioning step in WATBAL.

      DRAIN = DRN(NLAYR) * 10.0

!     HGS top-of-profile flux (cm -> mm), signed (+ = into profile).
!     Booked by Wbal as the coupled surface inflow in place of
!     RAIN+IRRAMT, which HGS already applied.
      SURF_IN = DRN_HGS(1) * 10.0

!     Components of SURF_IN (cm -> mm): irrigation credited from the
!     HGS nodal source (BC+ top sheet) and rain from the OLF interface.
      HGS_IRR  = DRN_HGS(11) * 10.0
      HGS_RAIN = DRN_HGS(12) * 10.0

      END SUBROUTINE hgs_data

C----------------------------------------------------------------------
      SUBROUTINE write_scalar_to_file(val, filename)
!     Appends exactly ONE physical line per call:
!       column 1-6 : integer day counter
!       columns 7+ : a single REAL value in F13.5 (fixed-point) format
!     Used for the DSSAT->HGS nitrate-leaching hand-off (NLEACHkgha),
!     where a single daily scalar (TLeachD, kg N/ha/d) is exported.
!     Day-counter auto-increment mirrors write_to_file so the routine
!     works both in one-process-per-day coupled runs and full-season
!     stand-alone runs.
      IMPLICIT NONE
      REAL,             INTENT(IN) :: val
      CHARACTER(LEN=*), INTENT(IN) :: filename

      CHARACTER(LEN=256)  :: full_filename
      CHARACTER(LEN=64)   :: out_line
      CHARACTER(LEN=512)  :: line
      INTEGER :: unit_read, unit_write, ios
      INTEGER :: day_counter, last_day
      LOGICAL :: file_exists

      full_filename = './data/' // TRIM(filename) // '.txt'
      INQUIRE(FILE=TRIM(full_filename), EXIST=file_exists)

!     Determine next day counter by scanning last line of existing file
      IF (file_exists) THEN
        last_day = 0
        OPEN(NEWUNIT=unit_read, FILE=TRIM(full_filename),
     &       STATUS='OLD', ACTION='READ', IOSTAT=ios)
        IF (ios /= 0) THEN
          PRINT *, '[HGS] write_scalar_to_file: cannot open ',
     &             TRIM(full_filename)
          RETURN
        END IF
        DO
          READ(unit_read, '(A)', IOSTAT=ios) line
          IF (ios /= 0) EXIT
          READ(line, *, IOSTAT=ios) day_counter
          IF (ios == 0) last_day = day_counter
        END DO
        CLOSE(unit_read)
        day_counter = last_day + 1
      ELSE
        day_counter = 1
      END IF

!     Open for append
      OPEN(NEWUNIT=unit_write, FILE=TRIM(full_filename),
     &     STATUS='UNKNOWN', ACTION='WRITE',
     &     POSITION='APPEND', IOSTAT=ios)
      IF (ios /= 0) THEN
        PRINT *, '[HGS] write_scalar_to_file: cannot append ',
     &           TRIM(full_filename)
        RETURN
      END IF

      WRITE(out_line, '(I6, 1X, F13.5)') day_counter, val
      WRITE(unit_write, '(A)') TRIM(out_line)
      CLOSE(unit_write)
      END SUBROUTINE write_scalar_to_file

C----------------------------------------------------------------------
      SUBROUTINE read_no3up_from_file(DAS, NO3UP)
!     Upward HGS->DSSAT NO3-N return across the coupling plane:
!     reads ./data/NO3UPkgha_{DAS-1}.inp (single value, kg N/ha/d)
!     written by the Python controller (ComputeDSSATDailyNO3ReturnMass)
!     after the HGS day DAS-1 run, alongside DRN_nodal_{DAS-1}.inp.
!     Non-blocking: returns 0.0 when the file is absent (stand-alone
!     runs, day 0, or days with no upward plane flux).
      IMPLICIT NONE
      INTEGER,          INTENT(IN)  :: DAS
      REAL,             INTENT(OUT) :: NO3UP

      CHARACTER(LEN=256) :: full_path, das_str
      INTEGER :: iunit, ios
      LOGICAL :: file_exists

      NO3UP = 0.0
      WRITE(das_str, '(I0)') DAS - 1
      full_path = './data/NO3UPkgha_' // TRIM(das_str) // '.inp'
      INQUIRE(FILE=TRIM(full_path), EXIST=file_exists)
      IF (.NOT. file_exists) RETURN

      OPEN(NEWUNIT=iunit, FILE=TRIM(full_path),
     &     STATUS='OLD', ACTION='READ', IOSTAT=ios)
      IF (ios /= 0) RETURN
      READ(iunit, *, IOSTAT=ios) NO3UP
      CLOSE(iunit)
      IF (ios /= 0) NO3UP = 0.0
      END SUBROUTINE read_no3up_from_file

