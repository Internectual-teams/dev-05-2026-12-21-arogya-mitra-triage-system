# Software Requirements Specification

## Arogya Mitra Triage System

  Document information   Value
  ---------------------- ------------------------------------------------
  Project                Arogya Mitra Triage System
  Organization           Sahyadri Regional Hospital Network
  Team                   Team-gamma
  Responsibility         Software Requirements Specification (SRS) Lead
  Version                1.1
  Status                 Draft for stakeholder review
  Prepared on            21 December 2026
  Specification style    IEEE 830-1998 structure

> **Clinical safety notice:** Arogya Mitra is a clinical
> decision-support tool, not an autonomous triage authority. It does not
> diagnose, prescribe, or replace a qualified clinician. An authorized
> clinical professional is responsible for the final triage decision.
> The application and model must never delay emergency assessment or
> treatment.

------------------------------------------------------------------------

# Document Control

## Revision History

  -----------------------------------------------------------------------
  Version                 Date                    Description
  ----------------------- ----------------------- -----------------------
  1.0                     21 December 2026        Initial SRS draft

  1.1                     21 December 2026        Clarified scope, made
                                                  requirements more
                                                  testable, added
                                                  priorities,
                                                  verification methods,
                                                  safety controls, and
                                                  traceability
  -----------------------------------------------------------------------

## Intended Audience

-   Hospital management and project stakeholders
-   Nurses and triage staff
-   Clinicians and clinical safety reviewers
-   Software developers and testers
-   Machine-learning engineers
-   Hospital IT and system administrators

## Requirement Language

The word **shall** indicates a mandatory requirement. **Should**
indicates a recommended requirement that may be deferred with
stakeholder agreement. **May** indicates an optional capability. Each
requirement has a unique identifier and a suggested verification method.
Requirements marked **TBC** require confirmation from the hospital or
project team; they are not assumed clinical policy.

------------------------------------------------------------------------

# 1. Introduction

## 1.1 Purpose

This Software Requirements Specification (SRS) defines the expected
behaviour, scope, interfaces, constraints, assumptions, and quality
requirements of the Arogya Mitra Triage System.

The purpose of this document is to create a shared and reviewable
understanding of what the project is expected to deliver before
implementation. It is intended to guide design, development, testing,
stakeholder review, and acceptance.

This SRS describes system requirements, not the internal implementation
design. Specific technologies, model algorithms, database products, and
integration protocols are not fixed unless explicitly approved by the
project stakeholders.

## 1.2 Scope

Arogya Mitra is an offline-capable triage decision-support system for
emergency and outpatient intake workflows at Sahyadri Regional Hospital
Network.

The system is intended to help authorized hospital staff organize
patient intake information and identify cases that may require more
urgent clinical attention. It will process approved intake information
and use an approved ensemble machine-learning model to generate an
urgency estimate for staff review.

The system shall provide three main feature areas:

1.  **Triage:** capture and validate intake information, request an
    urgency estimate, present the result with appropriate warnings, and
    record the clinician's final decision.
2.  **Reporting:** present operational summaries such as patient volume
    and distribution of records across configured urgency categories.
3.  **Integration:** exchange approved intake or triage data with
    configured local hospital systems using agreed interfaces.

The system is intended to: - Reduce manual effort in organizing intake
information. - Provide consistent decision-support information to
clinical staff. - Make the model suggestion and the final human decision
distinguishable and traceable. - Support local operation when public
internet access is unavailable. - Provide basic operational visibility
through reports.

The system is **not** intended to: - Diagnose a medical condition. -
Recommend or prescribe medication or treatment. - Replace a nurse's or
clinician's assessment. - Automatically admit, discharge, reject, or
deprioritize a patient. - Guarantee a patient's clinical outcome. -
Replace the hospital's approved triage policy or emergency response
procedure.

If the system, model, or local integration is unavailable, staff shall
follow the hospital's existing manual triage procedure.

## 1.3 Definitions, Acronyms, and Abbreviations

  -----------------------------------------------------------------------
  Term                                Definition
  ----------------------------------- -----------------------------------
  Triage                              Initial assessment and
                                      prioritization of a patient
                                      according to clinical urgency

  Intake record                       Information collected when a
                                      patient arrives for assessment

  Patient                             Person receiving or requesting care

  Encounter                           A particular visit or episode of
                                      care; one patient may have multiple
                                      encounters

  Urgency estimate                    Model-generated decision-support
                                      output indicating a possible
                                      urgency level

  Urgency category                    A hospital-approved label
                                      representing a priority group

  Ensemble model                      A machine-learning approach that
                                      combines outputs from multiple
                                      models

  Model version                       Identifier for a specific approved
                                      and deployed model release

  Clinician override                  A final human decision that differs
                                      from the model suggestion

  EHR                                 Electronic Health Record

  HIS                                 Hospital Information System

  ML                                  Machine Learning

  RBAC                                Role-Based Access Control

  Audit log                           Protected, time-stamped record of
                                      significant system actions

  Offline operation                   Core operation without access to
                                      the public internet

  Local runtime                       Application services and required
                                      data/model resources running on
                                      hospital-controlled local
                                      infrastructure

  TBC                                 To be confirmed by an authorized
                                      stakeholder
  -----------------------------------------------------------------------

## 1.4 References

1.  IEEE Std 830-1998, *IEEE Recommended Practice for Software
    Requirements Specifications* --- used as the structural reference
    for this document.
2.  Arogya Mitra Triage System project brief supplied for this project.
3.  Hospital-approved triage procedures, data governance policies,
    security policies, and clinical safety policies --- to be provided
    and approved by Sahyadri Regional Hospital Network.

This document follows an IEEE 830-style organization. It does not claim
certification, regulatory compliance, or clinical validation.

## 1.5 Overview of the Document

-   **Section 1 -- Introduction:** purpose, scope, terminology, and
    references.
-   **Section 2 -- Overall Description:** product context, users,
    operating environment, constraints, and assumptions.
-   **Section 3 -- Specific Requirements:** interfaces, functional
    behaviour, data, ML, safety, and non-functional requirements.
-   **Section 4 -- Use Cases:** representative user interactions.
-   **Section 5 -- Verification and Traceability:** how requirements
    will be checked and mapped to the ticket's acceptance criteria.
-   **Section 6 -- Open Issues:** decisions that require stakeholder
    confirmation.

------------------------------------------------------------------------

# 2. Overall Description

## 2.1 Product Perspective

Arogya Mitra is a decision-support application that fits into the
hospital's patient intake and triage workflow. Authorized staff enter or
import intake information. The application validates the information
and, when sufficient valid information is available, requests an urgency
estimate from a locally deployed ensemble model.

The model result is shown to the staff member as a suggestion. A
qualified clinical professional reviews the patient and records the
final triage decision. The system retains the model suggestion and final
decision as separate pieces of information.

The initial target is a local deployment in which core features do not
depend on public internet access. A local hospital network may be used
for communication between approved local components. Any connection to
an EHR/HIS is optional until the hospital supplies and approves the
relevant interface specification.

Arogya Mitra shall not be the only route by which a patient can receive
triage. The hospital's existing manual workflow remains the fallback
during downtime.

### 2.1.1 System Context

The system interacts with the following external actors or components:

  -----------------------------------------------------------------------
  Actor / component                   Interaction with Arogya Mitra
  ----------------------------------- -----------------------------------
  Triage staff                        Enter intake details and view model
                                      suggestions

  Clinician                           Review patient information and
                                      record the final decision

  Supervisor                          View authorized operational reports

  Administrator                       Manage approved users and local
                                      configuration

  Local data store                    Store intake records, model
                                      results, final decisions, and audit
                                      information

  Local ML service                    Receive approved input features and
                                      return a model result

  EHR/HIS                             Exchange approved data if a local
                                      integration is configured
  -----------------------------------------------------------------------

The specific EHR/HIS product, model-serving technology, and database
product are outside the scope of this requirements baseline and must be
selected during design.

### 2.1.2 High-Level Workflow

1.  An authorized staff member opens the application and starts or
    retrieves an intake encounter.
2.  The staff member enters the fields approved by the hospital, such as
    relevant patient details, symptoms, observations, and triage notes.
3.  The system validates required fields, formats, and configured
    ranges.
4.  If the input is valid and the local model service is available, the
    system sends only the approved model features for prediction.
5.  The system displays the urgency estimate, category, score if
    defined, model version, timestamp, and any warning.
6.  A qualified clinician reviews the patient and records the final
    triage decision.
7.  The system stores the intake record, model suggestion, final
    decision, and required audit details.
8.  Authorized users can view operational reports.
9.  If prediction or integration fails, the system displays the failure
    and supports the approved manual workflow.

## 2.2 Product Functions

### 2.2.1 Triage

The Triage feature shall: - Create and update patient intake
encounters. - Capture hospital-approved intake fields and triage
notes. - Validate required values and configured formats or ranges. -
Identify missing or invalid information before requesting a
prediction. - Submit approved features to the local ensemble model. -
Display the returned urgency estimate and its context. - Distinguish
model output from the final human decision. - Allow authorized clinical
staff to confirm, override, or decline a suggestion. - Record the final
decision and required reason for an override according to hospital
policy. - Provide a manual fallback when prediction is unavailable,
incomplete, or uncertain.

### 2.2.2 Reporting

The Reporting feature shall: - Display the number of intake encounters
in a selected period. - Display counts grouped by the configured urgency
categories. - Display operational counts such as records awaiting
review, where those statuses are defined. - Allow authorized users to
filter by date range. - Support department or unit filtering only where
the relevant data and permissions are configured. - Show the number of
records included in each result. - Display a clear empty state when no
records match the selected filters. - Identify incomplete or unavailable
data instead of presenting it as a complete report.

Reports are intended for operational monitoring. They are not a
substitute for patient-level clinical review and shall not be
represented as evidence of model accuracy unless a separately approved
evaluation process supports that claim.

### 2.2.3 Integration

The Integration feature shall: - Import intake data only from approved
and configured local sources. - Map incoming fields to the agreed
internal data structure. - Validate incoming records before accepting
them. - Transfer approved triage information to a configured local
EHR/HIS when enabled. - Record integration attempts and their
outcomes. - Handle unavailable systems, invalid messages, and duplicate
submissions safely. - Preserve locally stored records when an external
integration fails. - Support controlled retries for recoverable
failures.

The integration protocol, message structure, patient/encounter
identifiers, and field mapping are **TBC** until the hospital provides
the relevant system documentation.

## 2.3 User Classes and Characteristics

  -----------------------------------------------------------------------
  User class              Main responsibilities   Expected permissions
  ----------------------- ----------------------- -----------------------
  Triage nurse / intake   Register an encounter,  Create or update
  staff                   enter intake            permitted intake
                          information, view the   records; view triage
                          model suggestion        suggestions

  Clinician               Review the patient and  Review relevant
                          make the final triage   records; confirm,
                          decision                override, or decline
                                                  model suggestions

  Department supervisor   Monitor operational     View reports for
                          workload and trends     authorized
                                                  department(s)

  System administrator    Manage users, roles,    Administer approved
                          local configuration,    system settings
                          and operational         
                          maintenance             

  Technical support       Investigate technical   Access restricted
                          failures and            technical diagnostics;
                          integration status      patient data only when
                                                  explicitly authorized
  -----------------------------------------------------------------------

Users may have different levels of computer experience and may work
under time pressure. The interface should therefore use clear labels,
consistent navigation, readable status messages, and a small number of
steps for common tasks.

## 2.4 Operating Environment

The target operating environment is:

-   Hospital-managed desktop computers or laptops.
-   A supported browser or an agreed local application runtime.
-   Hospital-controlled local server or workstation infrastructure.
-   A local data store.
-   Locally available model files and model-inference service.
-   Optional communication over the hospital's local network.
-   No dependency on public internet access for core intake, local
    prediction, or reporting.

The exact operating system, browser versions, server capacity, database
technology, and deployment topology are **TBC** and must be documented
before installation.

## 2.5 Design and Implementation Constraints

1.  **Offline capability:** Core intake, local prediction, and reporting
    shall not require public internet access. Required runtime assets
    shall be hosted locally.
2.  **Local runtime:** The application, data store, and approved model
    service shall run on hospital-controlled infrastructure for the
    intended offline deployment.
3.  **Clinical authority:** The model output shall remain advisory. An
    authorized clinician is responsible for the final triage decision.
4.  **No unsafe automation:** The system shall not independently
    prescribe, discharge, refuse care, or delay emergency assessment
    based on a model output.
5.  **Approved model:** Only a versioned model that has passed the
    hospital's agreed review and release process may be enabled for
    operational use.
6.  **Privacy:** Patient information shall be accessible only to
    authorized users and handled according to hospital policy and
    applicable law.
7.  **Auditability:** Important data changes, prediction events,
    overrides, and integration outcomes shall be traceable.
8.  **Interoperability:** Data exchange shall use hospital-approved
    interfaces and field mappings.
9.  **Safe failure:** Missing data, model downtime, database errors, or
    integration outages shall produce clear failure states and preserve
    the manual workflow.
10. **Configuration governance:** Urgency categories, thresholds, and
    other clinical configuration shall be approved by clinical
    stakeholders and shall not be changed informally by ordinary users.
11. **Maintainability:** Application modules, configuration, and model
    versions shall be identifiable and documented.
12. **Test data:** Development and demonstration environments shall use
    synthetic or appropriately de-identified patient information.

## 2.6 User Documentation

The project deliverable should include: - A quick-start guide for triage
staff. - Instructions for creating and reviewing intake encounters. - An
explanation of the model suggestion, urgency labels, and limitations
approved by the hospital. - Instructions for viewing operational
reports. - Administrator instructions for local installation,
configuration, backup, and restore. - Troubleshooting instructions for
offline operation and integration failure.

## 2.7 Assumptions and Dependencies

The requirements depend on the following assumptions, which must be
confirmed:

-   The hospital will provide the approved intake form and mandatory
    field definitions.
-   Qualified clinical stakeholders will define the urgency categories
    and their meanings.
-   The hospital will provide or approve the clinical reference labels
    used for model training and evaluation.
-   Historical patient data will be lawfully available, appropriately
    governed, and checked for quality and representativeness.
-   The hospital will provide local infrastructure and user-account
    administration.
-   The hospital IT team will provide EHR/HIS interface documentation if
    integration is required.
-   Clinical stakeholders will define acceptable model evaluation
    criteria and release approval.
-   The hospital's existing manual triage process will remain available
    during system downtime.
-   Data retention, backup, and access policies will be supplied by the
    hospital.

------------------------------------------------------------------------

# 3. Specific Requirements

## 3.1 Requirement Priorities

Requirements are classified as:

-   **Must:** required for the intended first release and ticket scope.
-   **Should:** important, but may be scheduled after the core workflow
    if stakeholders approve.
-   **Could:** optional enhancement.

The priorities below are project planning labels, not clinical risk
classifications.

## 3.2 External Interface Requirements

### 3.2.1 User Interface

  -----------------------------------------------------------------------
  ID                Requirement       Priority          Verification
  ----------------- ----------------- ----------------- -----------------
  UI-01             The system shall  Must              Inspection / test
                    provide an intake                   
                    interface                           
                    containing the                      
                    fields approved                     
                    in the hospital                     
                    intake                              
                    specification.                      

  UI-02             The system shall  Must              Test
                    identify missing                    
                    or invalid values                   
                    and provide an                      
                    actionable                          
                    message.                            

  UI-03             The               Must              Inspection / test
                    model-generated                     
                    suggestion shall                    
                    be visually and                     
                    textually                           
                    distinguishable                     
                    from the                            
                    clinician's final                   
                    decision.                           

  UI-04             The interface     Must              Test
                    shall show                          
                    loading, success,                   
                    empty, and error                    
                    states for the                      
                    relevant                            
                    operations.                         

  UI-05             The interface     Must              Test
                    shall show the                      
                    model version and                   
                    prediction time                     
                    with each                           
                    displayed                           
                    prediction.                         

  UI-06             Urgency shall not Must              Inspection
                    be communicated                     
                    through colour                      
                    alone; a text                       
                    label shall also                    
                    be displayed.                       

  UI-07             Main intake       Should            Accessibility
                    workflows should                    test
                    be usable with                      
                    keyboard                            
                    navigation.                         

  UI-08             The interface     Should            Responsive UI
                    should remain                       test
                    readable at the                     
                    screen sizes                        
                    approved for                        
                    deployment.                         
  -----------------------------------------------------------------------

### 3.2.2 Software Interfaces

  -----------------------------------------------------------------------
  ID                Requirement       Priority          Verification
  ----------------- ----------------- ----------------- -----------------
  SI-01             The application   Must              Inspection /
                    shall access the                    integration test
                    local data store                    
                    through a                           
                    documented                          
                    software                            
                    interface.                          

  SI-02             The application   Must              Integration test
                    shall request                       
                    predictions                         
                    through a                           
                    documented                          
                    interface to the                    
                    local model                         
                    service.                            

  SI-03             The application   Should            Integration test
                    shall integrate                     
                    with an EHR/HIS                     
                    only when an                        
                    interface has                       
                    been approved and                   
                    configured.                         

  SI-04             The application   Must when         Test
                    shall validate    integration       
                    incoming and      enabled           
                    outgoing                            
                    integration data                    
                    against the                         
                    agreed field                        
                    mapping.                            

  SI-05             Core features     Must              Offline test
                    shall not depend                    
                    on public                           
                    internet                            
                    services.                           
  -----------------------------------------------------------------------

### 3.2.3 Communication Interfaces

  -----------------------------------------------------------------------
  ID                Requirement       Priority          Verification
  ----------------- ----------------- ----------------- -----------------
  CI-01             Communication     Must              Inspection
                    between local                       
                    application                         
                    components shall                    
                    use documented                      
                    interfaces.                         

  CI-02             Sensitive         Must              Security review
                    information                         
                    transmitted over                    
                    a network shall                     
                    use transport                       
                    protection                          
                    approved by                         
                    hospital IT.                        

  CI-03             If a required     Must              Failure test
                    local service is                    
                    unreachable, the                    
                    application shall                   
                    display a clear                     
                    error and shall                     
                    not falsely                         
                    report the                          
                    operation as                        
                    successful.                         
  -----------------------------------------------------------------------

## 3.3 Functional Requirements

### 3.3.1 Intake and Data Validation

  ----------------------------------------------------------------------------
  ID                Requirement       Priority          Verification
  ----------------- ----------------- ----------------- ----------------------
  FR-01             The system shall  Must              Functional test
                    allow an                            
                    authorized user                     
                    to create a                         
                    patient intake                      
                    encounter.                          

  FR-02             The system shall  Must              Functional test
                    capture the                         
                    patient and                         
                    encounter fields                    
                    approved by the                     
                    hospital.                           

  FR-03             The system shall  Must              Negative/positive test
                    validate all                        
                    configured                          
                    mandatory fields                    
                    before requesting                   
                    a model                             
                    prediction.                         

  FR-04             The system shall  Must              Boundary-value test
                    validate                            
                    configured field                    
                    formats and value                   
                    ranges.                             

  FR-05             The system shall  Must              UI test
                    identify which                      
                    fields require                      
                    correction when                     
                    validation fails.                   

  FR-06             An authorized     Must              Functional test
                    user shall be                       
                    able to correct                     
                    an intake record                    
                    before it is                        
                    finalized.                          

  FR-07             Each visit shall  Must              Data test
                    be associated                       
                    with a unique                       
                    encounter                           
                    identifier                          
                    according to the                    
                    agreed hospital                     
                    identifier                          
                    policy.                             

  FR-08             The system shall  Must              Duplicate-submission
                    detect a repeated                   test
                    submission for                      
                    the same                            
                    encounter when a                    
                    reliable                            
                    identifier is                       
                    available and                       
                    shall avoid                         
                    creating an                         
                    unintended                          
                    duplicate.                          

  FR-09             The system shall  Must              Data test
                    distinguish a                       
                    patient identity                    
                    from an                             
                    individual                          
                    encounter so that                   
                    repeat visits are                   
                    not incorrectly                     
                    merged.                             
  ----------------------------------------------------------------------------

### 3.3.2 Triage and Model Output

  -------------------------------------------------------------------------
  ID                Requirement        Priority          Verification
  ----------------- ------------------ ----------------- ------------------
  FR-10             The system shall   Must              Interface
                    submit only the                      inspection / test
                    approved input                       
                    features to the                      
                    locally deployed                     
                    ensemble model.                      

  FR-11             The model          Must              Model-interface
                    interface shall                      test
                    return a                             
                    configured urgency                   
                    category and any                     
                    approved score, or                   
                    a defined                            
                    error/uncertain                      
                    result.                              

  FR-12             The system shall   Must              Functional test
                    display the                          
                    returned category                    
                    and score, when                      
                    supplied, without                    
                    changing their                       
                    meaning.                             

  FR-13             The system shall   Must              Functional test
                    display the model                    
                    version and                          
                    prediction                           
                    timestamp with the                   
                    result.                              

  FR-14             The system shall   Must              UI inspection
                    clearly label the                    
                    model output as                      
                    advisory                             
                    decision-support                     
                    information.                         

  FR-15             An authorized      Must              Functional test
                    clinician shall be                   
                    able to record the                   
                    final triage                         
                    decision                             
                    separately from                      
                    the model                            
                    suggestion.                          

  FR-16             An authorized      Must              Functional test
                    clinician shall be                   
                    able to override                     
                    or decline a model                   
                    suggestion.                          

  FR-17             Where required by  Must when policy  Validation test
                    hospital policy,   requires          
                    the system shall                     
                    require an                           
                    override reason                      
                    before saving an                     
                    override.                            

  FR-18             The system shall   Must              Data/audit test
                    retain the model                     
                    suggestion and                       
                    final human                          
                    decision as                          
                    separate traceable                   
                    values.                              

  FR-19             If input is        Must              Failure/negative
                    incomplete, the                      test
                    model service is                     
                    unavailable, or                      
                    the model returns                    
                    an error or                          
                    uncertain result,                    
                    the system shall                     
                    show a clear                         
                    warning and                          
                    support the manual                   
                    triage workflow.                     

  FR-20             The system shall   Must              Workflow test
                    not block                            
                    emergency                            
                    assessment while                     
                    waiting for model                    
                    output.                              

  FR-21             The system shall   Must              Negative test
                    not interpret a                      
                    missing prediction                   
                    as a low-urgency                     
                    result.                              
  -------------------------------------------------------------------------

### 3.3.3 Reporting

  -------------------------------------------------------------------------
  ID                Requirement       Priority          Verification
  ----------------- ----------------- ----------------- -------------------
  FR-22             The system shall  Must              Report test
                    provide an                          
                    authorized                          
                    operational                         
                    report showing                      
                    the number of                       
                    encounters in the                   
                    selected                            
                    reporting period.                   

  FR-23             The system shall  Must              Report test
                    group encounter                     
                    counts by the                       
                    configured                          
                    urgency                             
                    categories.                         

  FR-24             The system should Should            Report test
                    display                             
                    operational                         
                    counts such as                      
                    pending review                      
                    and completed                       
                    triage when those                   
                    statuses are                        
                    defined.                            

  FR-25             Authorized users  Must              Filter test
                    shall be able to                    
                    filter reports by                   
                    a supported date                    
                    range.                              

  FR-26             Department or     Should            Permission/filter
                    unit filtering                      test
                    shall be                            
                    available only                      
                    when the relevant                   
                    field and user                      
                    permissions are                     
                    configured.                         

  FR-27             Each report shall Must              UI/report test
                    show the period                     
                    and number of                       
                    records included.                   

  FR-28             The system shall  Must              Empty-state test
                    display an                          
                    understandable                      
                    empty state when                    
                    no records match                    
                    the selected                        
                    filters.                            

  FR-29             The system shall  Must              Failure test
                    identify                            
                    incomplete or                       
                    unavailable                         
                    report data                         
                    rather than                         
                    presenting it as                    
                    complete.                           

  FR-30             Reports shall not Must              Access-control test
                    expose                              
                    patient-level                       
                    information to                      
                    users without                       
                    permission.                         
  -------------------------------------------------------------------------

### 3.3.4 Integration

  -----------------------------------------------------------------------
  ID                Requirement       Priority          Verification
  ----------------- ----------------- ----------------- -----------------
  FR-31             The system shall  Must when import  Integration test
                    import data only  enabled           
                    from configured                     
                    and approved                        
                    local sources.                      

  FR-32             The system shall  Must when import  Mapping test
                    map imported      enabled           
                    fields to the                       
                    approved internal                   
                    data structure.                     

  FR-33             The system shall  Must when import  Negative test
                    validate imported enabled           
                    records and                         
                    identify rejected                   
                    or incomplete                       
                    records.                            

  FR-34             The system shall  Should            Integration test
                    transfer approved                   
                    triage                              
                    information to a                    
                    configured local                    
                    EHR/HIS when that                   
                    integration is                      
                    enabled.                            

  FR-35             The system shall  Must when         Log inspection
                    record the status integration       
                    and timestamp of  enabled           
                    each integration                    
                    attempt.                            

  FR-36             An integration    Must              Failure test
                    failure shall not                   
                    silently delete                     
                    or discard a                        
                    locally saved                       
                    intake encounter.                   

  FR-37             The system shall  Should            Retry test
                    support a                           
                    controlled retry                    
                    for recoverable                     
                    integration                         
                    failures.                           

  FR-38             Retrying an       Must when retry   Duplicate/retry
                    integration       enabled           test
                    operation shall                     
                    not create a                        
                    duplicate                           
                    encounter when a                    
                    reliable                            
                    identifier is                       
                    available.                          
  -----------------------------------------------------------------------

### 3.3.5 Authentication, Authorization, and Audit

  ------------------------------------------------------------------------
  ID                Requirement        Priority          Verification
  ----------------- ------------------ ----------------- -----------------
  FR-39             Users shall        Must              Security test
                    authenticate                         
                    before accessing                     
                    protected patient                    
                    information.                         

  FR-40             The system shall   Must              Role-based access
                    restrict functions                   test
                    and records                          
                    according to                         
                    assigned roles.                      

  FR-41             The system shall   Must              Audit test
                    record significant                   
                    actions, including                   
                    encounter                            
                    creation/update,                     
                    prediction                           
                    generation, final                    
                    decision,                            
                    override, and                        
                    integration                          
                    failure.                             

  FR-42             Audit entries      Must              Audit inspection
                    shall include the                    
                    action, timestamp,                   
                    user or service                      
                    identity, and                        
                    related encounter                    
                    identifier where                     
                    applicable.                          

  FR-43             The system shall   Must              Negative security
                    prevent                              test
                    unauthorized users                   
                    from viewing or                      
                    changing protected                   
                    patient                              
                    information.                         
  ------------------------------------------------------------------------

## 3.4 Data Requirements

  ----------------------------------------------------------------------------
  ID                Requirement       Priority          Verification
  ----------------- ----------------- ----------------- ----------------------
  DR-01             Patient and       Must              Data inspection
                    encounter records                   
                    shall use                           
                    identifiers                         
                    defined by                          
                    hospital policy.                    

  DR-02             The data model    Must              Schema review
                    shall distinguish                   
                    patient identity,                   
                    encounter                           
                    details, intake                     
                    observations,                       
                    model output, and                   
                    final clinical                      
                    decision.                           

  DR-03             Each saved        Must              Data test
                    prediction shall                    
                    be associated                       
                    with the model                      
                    version and                         
                    prediction                          
                    timestamp.                          

  DR-04             If data           Must              Data test
                    normalization or                    
                    cleaning is                         
                    performed, the                      
                    system shall                        
                    preserve the                        
                    original input or                   
                    an approved                         
                    traceable                           
                    representation.                     

  DR-05             Data retention,   Must              Policy/configuration
                    archival,                           review
                    deletion, and                       
                    backup shall                        
                    follow hospital                     
                    policy and                          
                    applicable law.                     

  DR-06             Development and   Must              Data inspection
                    demonstration                       
                    environments                        
                    shall use                           
                    synthetic or                        
                    appropriately                       
                    de-identified                       
                    patient data.                       

  DR-07             Training and      Must for model    ML documentation
                    evaluation        release           review
                    datasets shall                      
                    have documented                     
                    provenance,                         
                    quality checks,                     
                    and approved                        
                    labels.                             

  DR-08             Access to patient Must              Access-control test
                    data shall be                       
                    limited to                          
                    authorized roles.                   
  ----------------------------------------------------------------------------

## 3.5 Machine-Learning Requirements

  -------------------------------------------------------------------------------
  ID                Requirement           Priority          Verification
  ----------------- --------------------- ----------------- ---------------------
  ML-01             The triage prediction Must              Model/configuration
                    feature shall use an                    review
                    ensemble model                          
                    approved for the                        
                    intended use by the                     
                    project and clinical                    
                    stakeholders.                           

  ML-02             The model shall use   Must              Feature review
                    only input features                     
                    approved for the                        
                    intended workflow.                      

  ML-03             The model shall be    Must              Dataset review
                    trained and evaluated                   
                    using data approved                     
                    for the intended                        
                    purpose.                                

  ML-04             Model evaluation      Must              Evaluation report
                    shall include metrics                   review
                    agreed with clinical                    
                    stakeholders and                        
                    shall report                            
                    performance by                          
                    urgency category.                       

  ML-05             Evaluation shall      Must              Confusion-matrix /
                    examine clinically                      case review
                    important                               
                    misclassifications,                     
                    including cases where                   
                    a more urgent case is                   
                    assigned a less                         
                    urgent category.                        

  ML-06             Where lawful and      Should            Subgroup evaluation
                    statistically                           review
                    meaningful data is                      
                    available, evaluation                   
                    should examine                          
                    performance across                      
                    relevant patient                        
                    groups.                                 

  ML-07             Each operational      Must              Release inspection
                    model release shall                     
                    have a unique version                   
                    identifier and                          
                    documented evaluation                   
                    information.                            

  ML-08             Model updates shall   Must              Process review
                    follow documented                       
                    review, validation,                     
                    approval, and                           
                    rollback procedures.                    

  ML-09             The system shall not  Must              Version-change test
                    silently replace the                    
                    active model version.                   

  ML-10             The system shall      Must              Negative test
                    return an explicit                      
                    error or uncertain                      
                    state when it cannot                    
                    provide a valid                         
                    prediction; it shall                    
                    not fabricate a                         
                    score.                                  

  ML-11             A model that fails    Must              Release-gate review
                    the hospital-approved                   
                    safety or performance                   
                    criteria shall not be                   
                    enabled for                             
                    operational use until                   
                    reviewed and                            
                    approved.                               
  -------------------------------------------------------------------------------

## 3.6 Non-Functional Requirements

### 3.6.1 Performance

Performance targets depend on the selected local hardware, model, and
expected workload. The following are **provisional engineering
targets**, not established clinical standards. They must be measured and
approved during deployment testing.

  -----------------------------------------------------------------------
  ID                Requirement       Priority          Verification
  ----------------- ----------------- ----------------- -----------------
  NFR-P-01          Under the agreed  Should            Performance test
                    normal test load,                   
                    at least 95% of                     
                    local                               
                    intake-record                       
                    retrieval                           
                    operations should                   
                    complete within 2                   
                    seconds.                            

  NFR-P-02          Under the agreed  Should            Model performance
                    normal test load                    test
                    and approved                        
                    hardware, at                        
                    least 95% of                        
                    valid local                         
                    prediction                          
                    requests should                     
                    return within 5                     
                    seconds.                            

  NFR-P-03          The interface     Must              UI timing test
                    shall show a                        
                    visible progress                    
                    state when an                       
                    operation takes                     
                    longer than 1                       
                    second.                             

  NFR-P-04          A prediction or   Must              Responsiveness
                    report operation                    test
                    shall not make                      
                    the intake                          
                    interface                           
                    unresponsive.                       

  NFR-P-05          Performance       Must              Test-report
                    results shall                       inspection
                    record the                          
                    hardware, dataset                   
                    size,                               
                    concurrency, and                    
                    model version                       
                    used for the                        
                    test.                               
  -----------------------------------------------------------------------

### 3.6.2 Scalability

  -----------------------------------------------------------------------
  ID                Requirement       Priority          Verification
  ----------------- ----------------- ----------------- -----------------
  NFR-S-01          The architecture  Should            Design review
                    should allow                        
                    additional                          
                    departments or                      
                    units to be                         
                    configured                          
                    without rewriting                   
                    core triage                         
                    logic.                              

  NFR-S-02          The data layer    Must              Data/load test
                    shall support                       
                    growth in                           
                    encounter records                   
                    without changing                    
                    the user-facing                     
                    workflow.                           

  NFR-S-03          Before            Must              Load-test report
                    operational                         
                    deployment, the                     
                    system shall be                     
                    load-tested                         
                    against a                           
                    workload agreed                     
                    with the                            
                    hospital.                           

  NFR-S-04          Report generation Must              Concurrent-load
                    shall not prevent                   test
                    intake and record                   
                    review under the                    
                    agreed normal                       
                    workload.                           
  -----------------------------------------------------------------------

### 3.6.3 Reliability and Availability

  -------------------------------------------------------------------------------
  ID                Requirement       Priority          Verification
  ----------------- ----------------- ----------------- -------------------------
  NFR-R-01          Core intake and   Must              Network-isolation test
                    locally hosted                      
                    prediction                          
                    functions shall                     
                    operate without                     
                    public internet                     
                    access.                             

  NFR-R-02          If the model      Must              Failure test
                    service is                          
                    unavailable,                        
                    staff shall still                   
                    be able to follow                   
                    the manual triage                   
                    workflow.                           

  NFR-R-03          The system shall  Must              Database-failure test
                    not display a                       
                    success state for                   
                    a record that was                   
                    not successfully                    
                    saved.                              

  NFR-R-04          Backup and        Must              Restore test
                    restore                             
                    procedures shall                    
                    be documented and                   
                    tested before                       
                    operational                         
                    deployment.                         

  NFR-R-05          The application   Must              Recovery test
                    shall recover to                    
                    a safe state                        
                    after a restart                     
                    or temporary                        
                    local service                       
                    interruption.                       

  NFR-R-06          A recoverable     Must              Recovery/data-integrity
                    failure shall not                   test
                    silently corrupt                    
                    or duplicate an                     
                    encounter.                          
  -------------------------------------------------------------------------------

### 3.6.4 Security and Privacy

  -------------------------------------------------------------------------
  ID                Requirement         Priority          Verification
  ----------------- ------------------- ----------------- -----------------
  NFR-SP-01         Protected patient   Must              Security test
                    information shall                     
                    be accessible only                    
                    to authenticated                      
                    and authorized                        
                    users.                                

  NFR-SP-02         Role permissions    Must              Permission review
                    shall follow the                      
                    principle of least                    
                    privilege.                            

  NFR-SP-03         Patient data at     Must              Security review
                    rest and in transit                   
                    shall be protected                    
                    using controls                        
                    approved by                           
                    hospital IT.                          

  NFR-SP-04         General application Must              Log inspection
                    logs shall not                        
                    contain unnecessary                   
                    sensitive patient                     
                    information.                          

  NFR-SP-05         The system shall    Must              Security test
                    provide session                       
                    handling                              
                    appropriate to the                    
                    hospital                              
                    environment,                          
                    including a                           
                    hospital-approved                     
                    inactivity policy.                    

  NFR-SP-06         Audit records shall Must              Security review
                    be protected                          
                    against                               
                    unauthorized                          
                    modification or                       
                    deletion.                             

  NFR-SP-07         Test data shall not Must              Data review
                    contain                               
                    identifiable                          
                    patient information                   
                    unless specifically                   
                    authorized under                      
                    hospital                              
                    governance.                           
  -------------------------------------------------------------------------

### 3.6.5 Usability and Accessibility

  ------------------------------------------------------------------------
  ID                Requirement        Priority          Verification
  ----------------- ------------------ ----------------- -----------------
  NFR-U-01          Common intake      Must              Usability review
                    tasks shall follow                   
                    a consistent and                     
                    understandable                       
                    workflow.                            

  NFR-U-02          Labels, validation Must              Usability review
                    messages, and                        
                    warnings shall use                   
                    clear language.                      

  NFR-U-03          Urgency shall be   Must              UI inspection
                    communicated                         
                    through text as                      
                    well as visual                       
                    styling.                             

  NFR-U-04          Main workflows     Should            Accessibility
                    should support                       test
                    keyboard                             
                    navigation.                          

  NFR-U-05          Text and controls  Must              UI test
                    shall remain                         
                    readable at the                      
                    screen sizes                         
                    approved for                         
                    deployment.                          

  NFR-U-06          Empty, loading,    Must              UI test
                    success, and error                   
                    states shall be                      
                    distinguishable.                     
  ------------------------------------------------------------------------

### 3.6.6 Maintainability and Portability

  ------------------------------------------------------------------------
  ID                Requirement        Priority          Verification
  ----------------- ------------------ ----------------- -----------------
  NFR-M-01          Application        Must              Code/design
                    components shall                     review
                    have clear                           
                    responsibilities                     
                    and documented                       
                    interfaces.                          

  NFR-M-02          Model versions and Must              Configuration
                    clinical                             review
                    configuration                        
                    changes shall be                     
                    identifiable and                     
                    documented.                          

  NFR-M-03          Setup, operation,  Must              Documentation
                    backup, restore,                     review
                    and                                  
                    troubleshooting                      
                    instructions shall                   
                    be provided.                         

  NFR-M-04          Normal operation   Must              Offline
                    shall not require                    deployment test
                    public internet                      
                    access or                            
                    externally hosted                    
                    runtime assets.                      

  NFR-M-05          Changes to one     Should            Code review
                    feature area                         
                    should not require                   
                    unnecessary                          
                    changes to                           
                    unrelated feature                    
                    areas.                               
  ------------------------------------------------------------------------

### 3.6.7 Safety and Clinical Governance

  ------------------------------------------------------------------------
  ID                Requirement       Priority          Verification
  ----------------- ----------------- ----------------- ------------------
  NFR-C-01          The interface     Must              UI inspection
                    shall state that                    
                    model output is                     
                    advisory and the                    
                    final decision                      
                    belongs to                          
                    authorized                          
                    clinical staff.                     

  NFR-C-02          A missing,        Must              Negative test
                    invalid, or                         
                    failed prediction                   
                    shall never be                      
                    displayed as a                      
                    low-urgency                         
                    result.                             

  NFR-C-03          The system shall  Must              Workflow review
                    not autonomously                    
                    deny, delay, or                     
                    deprioritize care                   
                    based only on                       
                    model output.                       

  NFR-C-04          A manual triage   Must              Failure/workflow
                    fallback shall                      test
                    remain available                    
                    during                              
                    application or                      
                    model failure.                      

  NFR-C-05          Urgency           Must              Approval-record
                    categories,                         review
                    thresholds, and                     
                    model release                       
                    criteria shall be                   
                    approved by                         
                    qualified                           
                    clinical                            
                    stakeholders                        
                    before                              
                    operational use.                    

  NFR-C-06          The system shall  Must              Audit/data test
                    preserve                            
                    sufficient                          
                    information to                      
                    review the model                    
                    suggestion and                      
                    final human                         
                    decision.                           

  NFR-C-07          Model performance Must              Governance review
                    and safety shall                    
                    be reviewed under                   
                    a process                           
                    approved by the                     
                    hospital.                           
  ------------------------------------------------------------------------

## 3.7 Error Handling

  -----------------------------------------------------------------------
  ID                Requirement       Priority          Verification
  ----------------- ----------------- ----------------- -----------------
  ER-01             Invalid intake    Must              Negative test
                    values shall                        
                    produce clear                       
                    validation                          
                    messages and                        
                    shall not be                        
                    submitted as                        
                    valid input.                        

  ER-02             Missing required  Must              Negative test
                    fields shall be                     
                    identified before                   
                    prediction is                       
                    requested.                          

  ER-03             A model timeout,  Must              Failure test
                    unavailable                         
                    service, or                         
                    invalid response                    
                    shall produce a                     
                    warning and                         
                    manual-workflow                     
                    fallback.                           

  ER-04             A local database  Must              Failure test
                    failure shall                       
                    produce an error                    
                    and shall not                       
                    falsely indicate                    
                    that a record was                   
                    saved.                              

  ER-05             An integration    Must              Integration
                    failure shall be                    failure test
                    recorded and                        
                    shown to                            
                    authorized users                    
                    without exposing                    
                    unnecessary                         
                    technical                           
                    details.                            

  ER-06             Unexpected errors Must              Security/UI test
                    shall be logged                     
                    securely; stack                     
                    traces and                          
                    sensitive patient                   
                    data shall not be                   
                    shown to ordinary                   
                    users.                              

  ER-07             The system shall  Should            UI/error test
                    distinguish                         
                    validation                          
                    errors, service                     
                    errors, and                         
                    permission errors                   
                    in its                              
                    user-facing                         
                    messages.                           
  -----------------------------------------------------------------------

------------------------------------------------------------------------

# 4. Use Cases

The following use cases describe representative system behaviour. They
do not define clinical triage policy.

## UC-01: Create an Intake Encounter

**Primary actor:** Triage staff

**Preconditions:** - The user is authenticated. - The user has
permission to create an intake encounter. - The application is
available.

**Main flow:** 1. The user selects the option to create an encounter. 2.
The system displays the configured intake fields. 3. The user enters the
available patient and intake information. 4. The user submits the form.
5. The system validates required fields and formats. 6. If validation
succeeds, the system creates or saves the encounter and displays its
identifier.

**Alternative flows:** - If required information is missing or invalid,
the system identifies the fields and asks the user to correct them. - If
the data store is unavailable, the system displays a save failure and
does not show a false success message. - If a duplicate encounter
submission is detected, the system follows the configured
duplicate-handling rule.

**Postconditions:** A valid encounter is saved, or the user receives a
clear failure message.

## UC-02: Request and Review an Urgency Estimate

**Primary actor:** Triage staff; final decision actor: authorized
clinician

**Preconditions:** - An intake encounter exists. - Required model input
fields are valid. - The local model service is configured.

**Main flow:** 1. The user requests an urgency estimate. 2. The system
validates the model input. 3. The system sends approved features to the
local model service. 4. The model service returns a category and any
configured score. 5. The system displays the result, model version,
timestamp, and advisory notice. 6. The clinician reviews the patient and
the model suggestion. 7. The clinician records the final triage
decision.

**Alternative flows:** - If input validation fails, the system
identifies the missing or invalid information. - If the model service is
unavailable or returns an error, the system displays a warning and
supports manual triage. - If the clinician disagrees with the
suggestion, the clinician records a different final decision and an
override reason where required.

**Postconditions:** The model result, if available, and the final human
decision are stored separately with traceability.

## UC-03: View an Operational Report

**Primary actor:** Department supervisor

**Preconditions:** - The user is authenticated and authorized to view
the requested report. - Report data is available.

**Main flow:** 1. The user opens the reporting area. 2. The user selects
a supported date range and any permitted filters. 3. The system
retrieves matching records. 4. The system displays encounter totals and
urgency-category counts. 5. The system shows the selected period and
number of included records.

**Alternative flows:** - If no records match, the system displays an
empty state. - If report data cannot be retrieved, the system displays
an error or incomplete-data notice. - If the user lacks permission, the
system denies access.

**Postconditions:** The user sees an authorized report or a clear
explanation of why it cannot be displayed.

## UC-04: Handle Local Model or Integration Failure

**Primary actor:** Triage staff; supporting actor: technical support

**Preconditions:** A local model or configured integration is
unavailable or returns an invalid response.

**Main flow:** 1. The system detects the failure. 2. The system records
the technical event without unnecessarily exposing patient details. 3.
The system displays a clear status message. 4. The system preserves any
successfully saved local encounter data. 5. Staff continue using the
approved manual triage procedure. 6. Technical support investigates and
restores the affected service.

**Postconditions:** The failure is visible and traceable; patient care
is not dependent on successful model or integration execution.

------------------------------------------------------------------------

# 5. Verification, Acceptance, and Traceability

## 5.1 Verification Methods

The project shall use the following verification methods as appropriate:

-   **Inspection:** review a document, interface, configuration, or code
    artefact.
-   **Functional test:** execute a workflow and compare the result with
    the requirement.
-   **Negative test:** supply invalid, missing, unauthorized, or
    unavailable inputs and verify safe behaviour.
-   **Integration test:** verify communication and data mapping between
    components.
-   **Performance test:** measure response time under a documented
    workload and hardware configuration.
-   **Security test:** verify authentication, authorization, privacy
    controls, and audit protection.
-   **Clinical review:** obtain review and approval from qualified
    hospital stakeholders. A software test alone cannot establish
    clinical safety.

## 5.2 Ticket Acceptance Criteria Mapping

  -----------------------------------------------------------------------
  Ticket acceptance criterion         SRS evidence
  ----------------------------------- -----------------------------------
  SRS document created in Markdown    This document is intended to be
                                      saved as
                                      `requirements_spec/SRS.md`.

  Includes Introduction, Overall      Sections 1, 2, and 3.
  Description, and Specific           
  Requirements                        

  Defines constraints including no    Section 2.5; also Sections 2.4,
  internet access and local runtime   3.2, and 3.6.

  Clear non-functional requirements   Sections 3.6.1 and 3.6.2.
  for performance and scalability     
  -----------------------------------------------------------------------

## 5.3 Requirement Verification Coverage

  -----------------------------------------------------------------------
  Requirement group                   Primary verification
  ----------------------------------- -----------------------------------
  UI-01 to UI-08                      UI inspection, functional and
                                      accessibility tests

  SI-01 to SI-05                      Interface inspection, integration
                                      and offline tests

  CI-01 to CI-03                      Interface review and local-service
                                      failure tests

  FR-01 to FR-09                      Intake, validation, identifier, and
                                      duplicate tests

  FR-10 to FR-21                      Model-interface, clinical review,
                                      audit, and failure tests

  FR-22 to FR-30                      Reporting, filter, empty-state, and
                                      permission tests

  FR-31 to FR-38                      Import/export, mapping, failure,
                                      and retry tests

  FR-39 to FR-43                      Authentication, role, and audit
                                      security tests

  DR-01 to DR-08                      Data model, data quality,
                                      retention, and access reviews

  ML-01 to ML-11                      Dataset, model evaluation,
                                      versioning, and release reviews

  NFR-P-01 to NFR-P-05                Measured performance tests

  NFR-S-01 to NFR-S-04                Architecture and load tests

  NFR-R-01 to NFR-R-06                Offline, failure, backup, restore,
                                      and recovery tests

  NFR-SP-01 to NFR-SP-07              Security and privacy reviews

  NFR-U-01 to NFR-U-06                Usability, accessibility, and UI
                                      tests

  NFR-M-01 to NFR-M-05                Code, configuration, and
                                      documentation reviews

  NFR-C-01 to NFR-C-07                Clinical workflow, audit, and
                                      governance reviews

  ER-01 to ER-07                      Validation and failure tests
  -----------------------------------------------------------------------

## 5.4 Release and Operational Acceptance Conditions

The system shall not be considered ready for real clinical use until all
of the following conditions are met:

1.  The hospital approves the intake fields, encounter identification
    rules, urgency categories, and manual fallback workflow.
2.  Qualified clinical stakeholders review and approve the intended use
    and limitations of the model.
3.  The model completes the agreed technical and clinical evaluation,
    including review of clinically important misclassifications.
4.  Authentication, role-based access, privacy, and audit controls are
    reviewed.
5.  Offline operation and local service failure handling are tested.
6.  Backup and restore procedures are tested.
7.  Any EHR/HIS integration is tested and approved by hospital IT.
8.  Performance targets are measured on the intended deployment hardware
    and accepted by stakeholders.
9.  User and administrator documentation is available.
10. Required clinical, technical, and operational approvals are
    recorded.

Passing software tests alone does not establish that the model is
clinically safe or suitable for patient care.

------------------------------------------------------------------------

# 6. Open Issues and Stakeholder Decisions

The following items are intentionally not invented in this SRS. They
require confirmation by the hospital or project team before
implementation or operational use.

  -----------------------------------------------------------------------
  ID                      Decision required       Responsible stakeholder
  ----------------------- ----------------------- -----------------------
  OI-01                   Exact mandatory intake  Clinical lead / nursing
                          fields and vital-sign   lead
                          fields                  

  OI-02                   Urgency category names, Clinical governance
                          definitions, and        team
                          thresholds              

  OI-03                   Clinical reference      Clinical lead / ML lead
                          labels and model        
                          evaluation acceptance   
                          criteria                

  OI-04                   Ensemble composition,   ML lead / technical
                          model input features,   lead
                          and inference interface 

  OI-05                   Supported operating     Hospital IT
                          system, browser, local  
                          hardware, and           
                          deployment topology     

  OI-06                   Database and local      Technical lead /
                          data-storage approach   hospital IT

  OI-07                   EHR/HIS product,        Hospital IT
                          protocol, field         
                          mapping, and identifier 
                          strategy                

  OI-08                   User roles,             Hospital administration
                          permissions, account    / IT
                          lifecycle, and session  
                          policy                  

  OI-09                   Data retention,         Data governance / IT
                          deletion, backup        
                          frequency, and recovery 
                          objectives              

  OI-10                   Applicable legal,       Hospital compliance /
                          privacy, security, and  legal team
                          regulatory obligations  

  OI-11                   Expected normal and     Hospital operations /
                          peak workload for       IT
                          performance testing     

  OI-12                   Report definitions,     Department supervisors
                          filters, and authorized 
                          audiences               
  -----------------------------------------------------------------------

## 6.1 Change Management

A proposed requirement change shall record: - Change identifier and
date. - Description and reason for the change. - Requirement identifiers
affected. - Impact on safety, privacy, scope, cost, and schedule. -
Person requesting the change. - Review and approval status.

Any change affecting clinical workflow, urgency categories, model
behaviour, patient data, or safety controls must be reviewed by the
appropriate hospital stakeholders before implementation.

## 6.2 Final Note

This SRS is a requirements baseline for project planning and development
review. Items marked as dependent on hospital policy or stakeholder
confirmation remain open. They must be resolved before the system is
used for real patient-care decisions.

**End of Software Requirements Specification.**
