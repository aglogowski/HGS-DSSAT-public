C=======================================================================
C  COPYRIGHT 2026
C  SALINITY, Subroutine
C  Calculates osmotic stress effects on root water uptake and soil 
C  water movement based on Hydrus-1D technical manual approach.
C  Reference: Simunek et al., HYDRUS-1D Technical Manual, 2013
C             (pc-progress.com)
C-----------------------------------------------------------------------
C  REVISION HISTORY
C  04/01/2026 AG/PS  Written - Draft implementation
C-----------------------------------------------------------------------
C  Called by: SPAM (for root water uptake reduction)
C             WATBAL (for optional osmotic effects on water movement)
C  Calls:     None
C=======================================================================

      SUBROUTINE SALINITY(CONTROL, ISWITCH,
     &    DLAYR, DUL, LL, NLAYR, SAT, SW, ST,             !Input
     &    EC_SW,                                          !Input - EC of soil solution per layer (dS/m)
     &    TRWUP, RWU,                                     !Input - potential uptake
     &    ALPHA_SALT, TRWUP_ADJ, RWU_ADJ)                 !Output - adjusted values

C-----------------------------------------------------------------------
      USE ModuleDefs
      USE ModuleData

      IMPLICIT NONE
      SAVE

C-----------------------------------------------------------------------
C     Interface variables
C-----------------------------------------------------------------------
      TYPE (ControlType), INTENT(IN) :: CONTROL
      TYPE (SwitchType),  INTENT(IN) :: ISWITCH

      INTEGER, INTENT(IN) :: NLAYR
      REAL, DIMENSION(NL), INTENT(IN) :: DLAYR, DUL, LL, SAT, SW, ST
      REAL, DIMENSION(NL), INTENT(IN) :: EC_SW    !Electrical conductivity of soil solution (dS/m)
      REAL, INTENT(IN) :: TRWUP                   !Potential total root water uptake (cm/d)
      REAL, DIMENSION(NL), INTENT(IN) :: RWU      !Potential root water uptake per layer (cm/d)

      REAL, DIMENSION(NL), INTENT(OUT) :: ALPHA_SALT  !Osmotic stress reduction factor per layer (0-1)
      REAL, INTENT(OUT) :: TRWUP_ADJ                  !Adjusted total potential root water uptake (cm/d)
      REAL, DIMENSION(NL), INTENT(OUT) :: RWU_ADJ     !Adjusted root water uptake per layer (cm/d)

C-----------------------------------------------------------------------
C     Local variables
C-----------------------------------------------------------------------
      INTEGER DYNAMIC, L

      CHARACTER*1 ISWSAL    !Salinity switch

C     Hydrus-1D osmotic stress parameters (van Genuchten S-shaped)
C     These could be read from a soil or species file; 
C     here we use default values from Hydrus-1D manual.
C
C     EC50  = EC at which yield is reduced by 50% (dS/m) - crop specific
C     SLOPE_P = Exponent for S-shaped response (dimensionless)
C
C     The osmotic head is: h_o = -3.6 * EC_sw  (cm of water, negative)
C     where EC_sw = electrical conductivity of the soil solution (dS/m)
C
C     The S-shaped reduction function (van Genuchten, 1987):
C       alpha_o(h_o) = 1 / (1 + (h_o / h_o50)^SLOPE_P)
C     where:
C       h_o50 = osmotic head at 50% reduction = -3.6 * EC50
C       SLOPE_P = exponent (typically 3 for most crops)
C
C     For the ADDITIVE stress model (Hydrus-1D option):
C       alpha = alpha_m(h) * alpha_o(h_o)  (multiplicative)
C     OR
C       alpha = min(alpha_m(h), alpha_o(h_o))  (threshold model)
C
C     We implement the MULTIPLICATIVE model here as the default.

      REAL EC50        !EC at 50% yield reduction (dS/m) - crop-specific
      REAL SLOPE_P     !Exponent for S-shaped response (-)
      REAL H_O         !Osmotic head (cm, negative)
      REAL H_O50       !Osmotic head at 50% reduction (cm, negative)
      REAL ALPHA_O     !Osmotic stress factor for layer L (0-1)

C     Cumulative EC for solute balance tracking (optional output)
      REAL, DIMENSION(NL) :: H_OSMOTIC   !Osmotic head per layer (cm)

C-----------------------------------------------------------------------
C     Default crop-specific salinity tolerance parameters
C     (These should ultimately come from the species file or FileX)
C     Example values for common DSSAT crops:
C       Maize:    EC50 = 5.9 dS/m,  SLOPE_P = 3.0
C       Wheat:    EC50 = 8.7 dS/m,  SLOPE_P = 3.0
C       Soybean:  EC50 = 7.5 dS/m,  SLOPE_P = 3.0
C       Rice:     EC50 = 5.0 dS/m,  SLOPE_P = 3.0
C       Cotton:  EC50 = 12.0 dS/m,  SLOPE_P = 3.0
C
C     Default values (to be overridden by FileX or species input):
      DATA EC50   / 5.9 /      ! dS/m - default for maize
      DATA SLOPE_P / 3.0 /     ! dimensionless

C-----------------------------------------------------------------------
      DYNAMIC = CONTROL % DYNAMIC
C     Use salinity switch from ISWITCH; default to 'N' if not set
      ISWSAL = ISWITCH % ISWSAL
      IF (ISWSAL .NE. 'Y' .AND. ISWSAL .NE. 'N') ISWSAL = 'N'

C***********************************************************************
C     Run Initialization
C***********************************************************************
      IF (DYNAMIC .EQ. RUNINIT .OR. DYNAMIC .EQ. SEASINIT) THEN
C-----------------------------------------------------------------------
C       Initialize output arrays
        DO L = 1, NLAYR
          ALPHA_SALT(L) = 1.0
          RWU_ADJ(L) = 0.0
          H_OSMOTIC(L) = 0.0
        ENDDO
        TRWUP_ADJ = 0.0

C       TODO: Read crop-specific EC50 and SLOPE_P from species file
C       or from a new section in the FileX.
C       CALL READ_SALT_PARAMS(CONTROL, EC50, SLOPE_P)

C       Calculate osmotic head at 50% reduction
        H_O50 = -3.6 * EC50    !(cm, negative value)

        RETURN

C***********************************************************************
C     Daily Rate Calculations
C***********************************************************************
      ELSEIF (DYNAMIC .EQ. RATE) THEN
C-----------------------------------------------------------------------
C       Check salinity switch - if off, no reduction
        IF (ISWSAL .NE. 'Y') THEN
          DO L = 1, NLAYR
            ALPHA_SALT(L) = 1.0
            RWU_ADJ(L) = RWU(L)
          ENDDO
          TRWUP_ADJ = TRWUP
          RETURN
        ENDIF

C       Calculate osmotic head at 50% reduction
C       (recalculated here in case EC50 changes, e.g. crop rotation)
        H_O50 = -3.6 * EC50    !(cm, negative value)

C       ---------------------------------------------------------------
C       Calculate osmotic stress reduction for each soil layer
C       Based on Hydrus-1D van Genuchten S-shaped salinity response
C       function (Eq. 2.23 in Hydrus-1D Technical Manual)
C       ---------------------------------------------------------------
        TRWUP_ADJ = 0.0

        DO L = 1, NLAYR
C         Calculate osmotic head from EC of soil solution
C         h_o = -3.6 * EC_sw  (cm)
C         Relationship: 1 dS/m EC ≈ 360 cm osmotic head (negative)
          H_O = -3.6 * EC_SW(L)
          H_OSMOTIC(L) = H_O

C         -------------------------------------------------------
C         S-shaped reduction function (van Genuchten, 1987):
C           alpha_o = 1.0 / (1.0 + (h_o / h_o50)^SLOPE_P)
C
C         Since both h_o and h_o50 are negative, the ratio is
C         positive. As EC increases, h_o becomes more negative,
C         the ratio h_o/h_o50 increases, and alpha_o decreases.
C         -------------------------------------------------------
          IF (EC_SW(L) .GT. 0.001 .AND. ABS(H_O50) .GT. 0.001) THEN
            ALPHA_O = 1.0 / (1.0 + (H_O / H_O50)**SLOPE_P)
          ELSE
C           No salinity - no reduction
            ALPHA_O = 1.0
          ENDIF

C         Limit alpha between 0 and 1
          ALPHA_O = MAX(0.0, MIN(1.0, ALPHA_O))

C         Store the osmotic reduction factor
          ALPHA_SALT(L) = ALPHA_O

C         -------------------------------------------------------
C         Apply multiplicative stress model:
C         Adjusted root water uptake = potential RWU * alpha_o
C         (The matric stress is already accounted for in ROOTWU)
C         -------------------------------------------------------
          RWU_ADJ(L) = RWU(L) * ALPHA_SALT(L)

C         Accumulate adjusted total potential uptake
          TRWUP_ADJ = TRWUP_ADJ + RWU_ADJ(L)

        ENDDO   !End layer loop

C***********************************************************************
C     Integration (optional - for solute transport tracking)
C***********************************************************************
      ELSEIF (DYNAMIC .EQ. INTEGR) THEN
C-----------------------------------------------------------------------
C       Future: integrate salt concentration changes due to
C       irrigation water quality, fertilizer salts, leaching, etc.
C       This would require coupling with a solute transport module.

C***********************************************************************
C     Output
C***********************************************************************
      ELSEIF (DYNAMIC .EQ. OUTPUT .OR. DYNAMIC .EQ. SEASEND) THEN
C-----------------------------------------------------------------------
C       Optional: Write salinity stress output to file
C       CALL OPSALINITY(CONTROL, ISWITCH,
C    &    EC_SW, ALPHA_SALT, H_OSMOTIC, NLAYR)

C***********************************************************************
      ENDIF   !End of DYNAMIC IF construct
C***********************************************************************

      RETURN
      END SUBROUTINE SALINITY

C=======================================================================
C  VARIABLE DEFINITIONS:
C-----------------------------------------------------------------------
C  ALPHA_O     Osmotic stress reduction factor (0-1, 1=no stress)
C  ALPHA_SALT(L)  Osmotic stress reduction factor for layer L (0-1)
C  EC50        EC of soil solution at 50% yield reduction (dS/m)
C  EC_SW(L)    Electrical conductivity of soil solution in layer L (dS/m)
C  H_O         Osmotic head in a soil layer (cm, negative value)
C  H_O50       Osmotic head at 50% yield reduction (cm, negative value)
C  H_OSMOTIC(L) Osmotic head for soil layer L (cm)
C  RWU(L)      Potential root water uptake from layer L (cm/d)
C  RWU_ADJ(L)  Adjusted root water uptake after osmotic stress (cm/d)
C  SLOPE_P     Exponent for S-shaped salinity response function (-)
C  TRWUP       Total potential root water uptake (cm/d)
C  TRWUP_ADJ   Adjusted total potential root water uptake (cm/d)
C=======================================================================