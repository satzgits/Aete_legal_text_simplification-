"""
Quick Training Dataset Generator
Creates high-quality simplified versions for fast training
"""

import pandas as pd

# High-quality manual simplifications for better training
training_pairs = [
    # Government/Legal Examples
    {
        "complex_text": "The aforementioned clause is subject to adjudication upon receipt of requisite documentation.",
        "simple_text": "The clause mentioned above will be decided after we receive the required documents."
    },
    {
        "complex_text": "The circular's expansive definitional clause effectively widens the regulatory net beyond what the parent statute appears to contemplate.",
        "simple_text": "The circular's definition expands the rules beyond what the original law intended."
    },
    {
        "complex_text": "The editorial underscores the imperative of instituting a comprehensive framework to reconcile competing regulatory mandates.",
        "simple_text": "The editorial highlights the need to create a complete system that balances different regulations."
    },
    {
        "complex_text": "The five-judge bench upheld Section 6A of the Citizenship Act, granting citizenship to those who entered Assam before 24 March 1971, bringing legal certainty to thousands of immigrants.",
        "simple_text": "The five judges approved Section 6A, which gives citizenship to people who came to Assam before March 1971. This helps thousands of immigrants."
    },
    {
        "complex_text": "The trajectory of recent policy pronouncements reflects an incipient but discernible shift towards a more interventionist regulatory architecture.",
        "simple_text": "Recent policy statements show a clear move toward stronger government regulation."
    },
    {
        "complex_text": "The scheme's centralised data architecture amplifies long-standing anxieties about surveillance, profiling, and function creep.",
        "simple_text": "The system's central database increases worries about government monitoring and misuse of data."
    },
    {
        "complex_text": "The court's interpretive move, by reading expansive powers into a broadly worded provision, risks unsettling the delicate separation of powers.",
        "simple_text": "The court's decision to give broad powers to a vague law might upset the balance between government branches."
    },
    {
        "complex_text": "The court's guarded endorsement of executive latitude signals a renewed deference to policy choices embedded in complex economic trade-offs.",
        "simple_text": "The court's careful approval shows respect for government decisions about complicated economic issues."
    },
    {
        "complex_text": "The explanatory note's invocation of international best practices is selective and omits reference to contrary comparative experience.",
        "simple_text": "The explanation only mentions some international examples and ignores others that don't support the argument."
    },
    {
        "complex_text": "Pursuant to the regulations stipulated in section 5, all beneficiaries must submit their applications prior to the designated deadline.",
        "simple_text": "According to section 5 rules, everyone must submit their applications before the deadline."
    },
    
    # IMF/Financial Examples
    {
        "complex_text": "The IMF's mission is to ensure global monetary cooperation and financial stability.",
        "simple_text": "The IMF works to help countries cooperate on money matters and keep finances stable."
    },
    {
        "complex_text": "The IMF's policy advice is tailored to the specific needs and circumstances of member countries.",
        "simple_text": "The IMF gives advice based on each country's specific situation and needs."
    },
    {
        "complex_text": "The Fund provides technical assistance to strengthen institutional capacity in macroeconomic policy formulation.",
        "simple_text": "The Fund helps countries build better systems for managing their economies."
    },
    {
        "complex_text": "The multilateral surveillance framework enables the assessment of global economic spillovers.",
        "simple_text": "The international monitoring system helps track how economic problems spread between countries."
    },
    {
        "complex_text": "Conditionality attached to IMF lending programs is designed to ensure macroeconomic adjustment and structural reform.",
        "simple_text": "IMF loans come with requirements to fix economic problems and improve government systems."
    },
    
    # Administrative/Bureaucratic Examples
    {
        "complex_text": "The committee shall convene to deliberate on matters pertaining to the allocation of resources.",
        "simple_text": "The committee will meet to discuss how to divide resources."
    },
    {
        "complex_text": "The implementation of the aforementioned policy shall be effectuated in accordance with the provisions set forth in the regulatory framework.",
        "simple_text": "The policy will be put into action following the rules in the regulations."
    },
    {
        "complex_text": "Stakeholders are hereby notified that failure to comply with the stipulated requirements may result in punitive measures.",
        "simple_text": "Everyone is warned that not following the requirements may lead to penalties."
    },
    {
        "complex_text": "The jurisdiction of the tribunal encompasses all disputes arising from contractual obligations between the parties.",
        "simple_text": "The tribunal handles all disagreements about contract duties between the parties."
    },
    {
        "complex_text": "The notification hereby supersedes all prior communications pertaining to the subject matter.",
        "simple_text": "This notice replaces all previous messages about this topic."
    },
    
    # Legal Examples
    {
        "complex_text": "The petitioner contends that the respondent's actions constitute a material breach of the contractual agreement.",
        "simple_text": "The petitioner claims the respondent seriously broke the contract."
    },
    {
        "complex_text": "The statutory provision in question grants discretionary authority to the executive branch.",
        "simple_text": "The law in question gives the executive branch the power to decide."
    },
    {
        "complex_text": "The appellant has exhausted all available remedies under the applicable legal framework.",
        "simple_text": "The appellant has tried all possible legal solutions available."
    },
    {
        "complex_text": "The doctrine of legitimate expectation precludes arbitrary revocation of established benefits.",
        "simple_text": "The law prevents the government from suddenly taking away established benefits without reason."
    },
    {
        "complex_text": "The court determined that the impugned provision is constitutionally permissible notwithstanding the objections raised.",
        "simple_text": "The court decided the challenged rule is allowed by the constitution despite the complaints."
    },
    
    # Policy/Regulatory Examples
    {
        "complex_text": "The regulatory authority shall promulgate guidelines to ensure compliance with environmental standards.",
        "simple_text": "The regulatory authority will create guidelines to make sure environmental standards are followed."
    },
    {
        "complex_text": "The proposed amendments seek to harmonize domestic legislation with international obligations.",
        "simple_text": "The suggested changes aim to align local laws with international agreements."
    },
    {
        "complex_text": "The assessment criteria encompass quantitative and qualitative parameters as delineated in the annexure.",
        "simple_text": "The evaluation standards include number-based and quality measures listed in the attachment."
    },
    {
        "complex_text": "The transitional provisions facilitate the gradual migration to the new regulatory regime.",
        "simple_text": "The temporary rules help with the slow switch to the new regulations."
    },
    {
        "complex_text": "The consultative process ensures stakeholder participation in policy formulation.",
        "simple_text": "The consultation process ensures everyone involved can help shape the policy."
    },
    
    # From user's CSV files
    {
        "complex_text": "The court's decision to quash the Gujarat government's order to release the Bilkis Bano convicts was grounded in the principle that remission applications must respect the rule of law.",
        "simple_text": "The court cancelled the Gujarat government's order to release the convicts because remission requests must follow the law."
    },
    {
        "complex_text": "The verdict reinforces the constitutional mandate that executive clemency cannot be exercised arbitrarily.",
        "simple_text": "The decision confirms that government pardons cannot be given without proper reasons."
    },
    {
        "complex_text": "The ruling establishes a precedent that jurisdictional competence is non-negotiable in matters of criminal justice.",
        "simple_text": "The ruling sets a rule that proper authority is required in criminal justice cases."
    },
]

# Convert to DataFrame
df = pd.DataFrame(training_pairs)

# Add more variations by paraphrasing
additional_pairs = [
    {
        "complex_text": "The documentation must be furnished to the designated authority within the prescribed timeframe.",
        "simple_text": "The documents must be given to the proper authority within the set time limit."
    },
    {
        "complex_text": "The beneficiaries shall be entitled to receive compensation as per the terms enumerated herein.",
        "simple_text": "The beneficiaries will get compensation according to the terms listed here."
    },
    {
        "complex_text": "The administrative body retains the prerogative to modify the guidelines at its discretion.",
        "simple_text": "The administrative body can change the guidelines whenever it wants."
    },
    {
        "complex_text": "The applicant must demonstrate compliance with all eligibility criteria specified in the notification.",
        "simple_text": "The applicant must prove they meet all the requirements listed in the notice."
    },
    {
        "complex_text": "The respondent is obligated to furnish a detailed explanation for the alleged non-compliance.",
        "simple_text": "The respondent must give a detailed reason for the claimed rule-breaking."
    },
]

df_additional = pd.DataFrame(additional_pairs)
df = pd.concat([df, df_additional], ignore_index=True)

# Save to CSV
output_file = "aete_training_data.csv"
df.to_csv(output_file, index=False, encoding='utf-8')

print(f"✅ Created {len(df)} high-quality training pairs")
print(f"💾 Saved to: {output_file}")
print(f"\n📊 Sample pairs:")
for idx, row in df.head(3).iterrows():
    print(f"\n{idx+1}. Complex: {row['complex_text'][:80]}...")
    print(f"   Simple:  {row['simple_text'][:80]}...")
