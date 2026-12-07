# The sales tools lab

Names in a job description tell you which tools a team uses. Learn the records and decisions that move between those tools. A small team may combine them in one platform. A larger team may use several specialized systems and need explicit rules for ownership, synchronization, and corrections.

| Category | What you do with it | Examples |
|---|---|---|
| CRM | Record account ownership, activity, next steps, stage changes, and outcomes | [Salesforce](https://trailhead.salesforce.com/content/learn/modules/leads_opportunities_lightning_experience/create-and-convert-leads-lightning), [HubSpot](https://knowledge.hubspot.com/records/use-lifecycle-stages) |
| Account and contact research | Find organizations and people by criteria and verify why they fit | [LinkedIn Sales Navigator](https://business.linkedin.com/sell/sales-navigator/how-to-prospect), [Apollo](https://www.apollo.io/product/prospect), ZoomInfo |
| Enrichment and routing | Fill an approved missing field, record its source, and decide where the record goes | [Clay waterfalls](https://university.clay.com/docs/building-a-data-waterfall), data providers and CRM rules |
| Sales engagement | Organize calls, approved emails, manual tasks, stop rules and replies | [Salesloft Cadence](https://help.salesloft.com/s/article/Salesloft-Cadence), Outreach |
| Conversation review and coaching | Review permitted recordings or notes and choose one behavior to improve | Gong, Chorus, peer call review |
| Scheduling and reporting | Book agreed next steps and report reliable activity and outcomes | Calendar tools and CRM reports |

Features, access levels, and prices change. Start with a free training sandbox or the practice spreadsheet. [HubSpot Inbound Sales](https://academy.hubspot.com/courses/inbound-sales) covers conversations. [Salesforce Trailhead](https://trailhead.salesforce.com/content/learn/modules/leads_opportunities_lightning_experience/create-and-convert-leads-lightning) gives you a practice lead to convert.

## Trace one record

```text
Account evidence → Contact match → CRM record → Approved activity
                                    ↑                 ↓
                        Owner and next step ← Buyer response
```

Trace Northmill through that flow. Use the job posting to document a role and check its date. Separate the account's public evidence from the person you assign to the record. Before the contact enters any sequence, check the existing CRM owner, source, eligibility, and suppression.

With an enrichment waterfall, an approved provider searches for a field first. A second provider tries only if the first one has no usable result. Save the source and date of the match. If providers disagree about a role, use an authoritative current source or mark it unknown. Resolving a contact detail establishes a possible destination. The decision to contact the person still follows the rules for that channel.

### Practice with an AI draft

Give the tool a fictional account brief, its sources, the intended buyer, and the product's approved facts. Ask for two drafts under 90 words. Require it to label observed facts and hypotheses. Select one message yourself. Check each factual claim, remove irrelevant personalization, and verify that the ask is easy to answer. Do the same for a follow-up and write a clear stop condition.

Keep drafts in the sandbox. In a work environment, follow approved rules for uploading data and recording calls. A rep should be able to explain why any message was sent and stop further messages when a person declines.

### Reasoning check

A data provider returns an email and a new job title. The company's team page shows the old title. What should you record?

<details>
<summary>Worked answer</summary>
<p>Record both sources and their dates. Mark the role as unverified and hold the draft. Look for current evidence that the person owns the workflow. If you cannot confirm that, use a different verified role or leave the account without an active outreach task.</p>
</details>

## Before real outreach

Use your employer's approved process and check the law for the recipient and channel. U.S. commercial email rules can apply to business recipients. Canadian rules for commercial electronic messages generally require consent, identification, and an unsubscribe mechanism, with specific exceptions. A public address alone does not establish consent. Check official sources and record the applicable basis. Honor stop requests in the CRM and any engagement tool. [FTC CAN-SPAM guide](https://www.ftc.gov/business-guidance/resources/can-spam-act-compliance-guide-business) · [CRTC CASL FAQ](https://crtc.gc.ca/eng/com500/faq500.htm) · [CRTC business telemarketing rules](https://crtc.gc.ca/eng/phone/telemarketing/biz.htm)

## Key terms

- **Sales engagement platform**: A tool that schedules and records outreach tasks across channels.
- **Data enrichment waterfall**: A sequence of approved sources checked in order to fill a missing field.
- **Suppression**: A record that prevents a person or destination from receiving further outreach covered by the stop rule.
