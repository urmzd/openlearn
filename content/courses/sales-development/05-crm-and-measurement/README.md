# CRM and Measurement

A sales team needs to know who owns the next step and why that step makes sense. A customer relationship management system (CRM) keeps that information together. The same records help a team see where prospects stall. Start in a spreadsheet so you can inspect every row. Then practice the equivalent steps in a CRM sandbox.

> **Learning objectives**
> - Choose fields that let a colleague continue a conversation.
> - Use a cohort and consistent denominators to diagnose a bottleneck.
> - Separate accepted handoffs, open pipeline value, and closed revenue.

## Record what happened

| Record | What it holds |
|---|---|
| Account | Organization, segment, verified fit and assigned owner |
| Contact or lead | Person or role, source, permission or suppression status, and current stage |
| Activity | Dated attempt or conversation, channel and outcome |
| Next task | Specific next step, owner and due date |
| Opportunity | A potential deal created when the team's criteria are met |

Names and stages vary. In [Salesforce Trailhead](https://trailhead.salesforce.com/content/learn/modules/prospect-tracking-with-salesforce-leads-quick-look/track-prospects-with-salesforce-leads), converting a lead can create or connect an account and contact and optionally create an opportunity. [HubSpot's lifecycle stages](https://knowledge.hubspot.com/records/use-lifecycle-stages) give another model. Marketing-qualified lead (MQL) and sales-qualified lead (SQL) need local definitions before you use them in a report.

For Northmill, record the sixth-site plan as a source-backed fact. Mark handoff friction as a hypothesis until the buyer describes it. After the call, save the buyer's stated workflow, unknown budget and authority, the agreed review, and the owner. Check who else has contacted the account before adding a task.

## Work a funnel by hand

Fernbridge contacts 100 unique prospects from one segment in a week. Count their outcomes over the next 30 days. In this example, each stage counts distinct people from that cohort. Three accepted handoffs create three separate opportunities.

| Stage | Count | Conversion from the prior stage |
|---|---:|---:|
| Contacted | 100 | Starting cohort |
| Had a substantive conversation | 20 | 20 / 100 = 20% |
| Booked a meeting | 10 | 10 / 20 = 50% |
| Held the meeting | 8 | 8 / 10 = 80% |
| Handoff accepted by the account executive | 4 | 4 / 8 = 50% |
| Opportunity created | 3 | 3 / 4 = 75% |

The opportunity amounts are $12,000, $18,000, and $20,000. Sourced pipeline in this example is $50,000. The table gives no closed revenue. If an account already has an open opportunity, use the team's attribution rule before counting it.

With these rates, 150 comparable prospects would produce about 6 accepted handoffs. This is a planning estimate. The original cohort gives no reason to assume the same rate in a different segment. Check whether doubling activity would reduce research quality or outpace the team's meeting capacity.

## Improve one step

Review rejected handoffs before increasing outreach. If two of the four rejections came from a different buyer role, tag role fit and compare the next cohort. Keep the offer and channel constant for that check. Track opt-outs and complaints alongside outcomes. Record sample size and collection dates so you can compare cohorts with the same time to mature.

### Reasoning check

An SDR sends 150 emails to 100 people. Ten book, eight attend, and four handoffs meet the team's criteria. What are the booking rate, show rate, and meeting-to-accepted rate?

<details>
<summary>Worked answer</summary>
<p>The prospect booking rate is 10/100 or 10%. The show rate is 8/10 or 80%. The held-to-accepted rate is 4/8 or 50%. A sends-based booking rate answers a different question. Record it with its own denominator if the team uses it.</p>
</details>

## Practice

Make ten fictional rows. Add an open task, a duplicate contact, a meeting that never happened, a suppression, and an accepted handoff. Audit the rows before calculating rates. Ask a practice partner to explain their next action using your notes alone. Compare your work with [Salesforce's pipeline basics](https://trailhead.salesforce.com/content/learn/modules/sales-pipeline-basics/build-a-healthy-sales-pipeline).

## Key terms

- **Customer relationship management (CRM)**: A system that stores account, contact, activity, and deal records so a team can coordinate work.
- **Funnel cohort**: A defined group that enters a process in a given window and is followed through later stages.
- **Show rate**: The number of meetings held divided by the number booked for the same set of meetings.
- **Sourced pipeline**: The value of opportunities credited to a source under the team's attribution rule.
