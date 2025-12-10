from pulp import *
import pandas as pd
import numpy as np

# ====================================================================
# [1] ՏՎՅԱԼՆԵՐԻ ՆԵՐՄՈՒԾՈՒՄ (ՄԱԹԵՄԱՏԻԿԱԿԱՆ ՊԱՐԱՄԵՏՐԵՐ)
# ====================================================================

# Արտադրվող ապրանքների ցանկ (J)
PRODUCTS = ['Ապրանք_A', 'Ապրանք_B', 'Ապրանք_C', 'Ապրանք_D']

# Ռեսուրսների ցանկ (I)
RESOURCES = ['Հումք_Պլաստիկ', 'Աշխատաժամանակ', 'Մեքենա_Ժամ', 'Պահեստի_Տարածք']

# 1.1. Առկա Ռեսուրսների Սահմանափակումներ (Ri)
RESOURCE_LIMITS = {
    'Հումք_Պլաստիկ': 1200,  # 1200 միավոր
    'Աշխատաժամանակ': 450,   # 450 ժամ
    'Մեքենա_Ժամ': 180,      # 180 ժամ
    'Պահեստի_Տարածք': 200   # 200 քմ
}

# 1.2. Շահույթի Գործակիցներ (Cj)
PROFIT_PER_UNIT = {
    'Ապրանք_A': 6.5,
    'Ապրանք_B': 4.8,
    'Ապրանք_C': 7.0,
    'Ապրանք_D': 5.2
}

# 1.3. Ռեսուրսների Ծախսեր (Aij) - Տեխնոլոգիական Մատրից
RESOURCE_USAGE = {
    'Ապրանք_A': {'Հումք_Պլաստիկ': 2.5, 'Աշխատաժամանակ': 0.6, 'Մեքենա_Ժամ': 0.3, 'Պահեստի_Տարածք': 0.5},
    'Ապրանք_B': {'Հումք_Պլաստիկ': 1.8, 'ԱԱշխատաժամանակ': 1.1, 'Մեքենա_Ժամ': 0.9, 'Պահեստի_Տարածք': 0.4},
    'Ապրանք_C': {'Հումք_Պլաստիկ': 3.5, 'Աշխատաժամանակ': 0.7, 'Մեքենա_Ժամ': 0.6, 'Պահեստի_Տարածք': 0.8},
    'Ապրանք_D': {'Հումք_Պլաստիկ': 1.0, 'Աշխատաժամանակ': 1.5, 'Մեքենա_Ժամ': 0.2, 'Պահեստի_Տարածք': 0.3}
}


def create_and_solve_model(is_integer=False, required_min_c=0):
    """
    Սահմանում և լուծում է LP կամ ILP մոդելը։
    :param is_integer: Եթե True, օգտագործում է LpInteger (ILP/Branch and Bound)
    :param required_min_c: Ապրանք C-ի մինիմալ արտադրական պահանջը
    """
    
    prob_name = "ILP_Model" if is_integer else "LP_Model"
    prob = LpProblem(prob_name, LpMaximize)
    
    # ՈՐՈՇՄԱՆ ՓՈՓՈԽԱԿԱՆՆԵՐԻ ՍԱՀՄԱՆՈՒՄ
    var_type = LpInteger if is_integer else LpContinuous
    production_vars = LpVariable.dicts("X", PRODUCTS, lowBound=0, cat=var_type)
    
    # ՆՊԱՏԱԿԱՅԻՆ ՖՈՒՆԿՑԻԱՅԻ ՍԱՀՄԱՆՈՒՄ (Z = Sum(Cj * xj))
    prob += lpSum([PROFIT_PER_UNIT[i] * production_vars[i] for i in PRODUCTS]), "Ընդհանուր_Շահույթ"
    
    # ՍԱՀՄԱՆԱՓԱԿՈՒՄՆԵՐԻ ԳԵՆԵՐԱՑԻԱ (Sum(Aij * xj) <= Ri)
    for resource in RESOURCES:
        total_usage = lpSum([RESOURCE_USAGE[product][resource] * production_vars[product] 
                             for product in PRODUCTS])
        prob += total_usage <= RESOURCE_LIMITS[resource], f"{resource}_Սահմանափակում"
        
    # ԼՐԱՑՈՒՑԻՉ ՊԱՀԱՆՋՆԵՐ (ILP ՄՈԴՈՒԼԻ ՀԱՄԱՐ)
    if required_min_c > 0:
        # Ապրանք C-ն պետք է արտադրվի մինիմում 30 միավոր
        prob += production_vars['Ապրանք_C'] >= required_min_c, "Ապրանք_C_Մին_Պահանջարկ"
        
    # ԼՈՒԾՈՒՄ
    prob.solve()
    
    return prob, production_vars

def generate_report(prob, production_vars):
    """Վերլուծում է արդյունքները և տպում Pandas-ի հաշվետվությունը։"""
    
    if prob.status != 1:
        print(f"Խնդիրը չի լուծվել կամ անհնարին է: {LpStatus[prob.status]}")
        return

    # ---------------- 1. ՕՊՏԻՄԱԼ ՊԼԱՆԻ ՀԱՇՎԵՏՎՈՒԹՅՈՒՆ ----------------
    optimal_plan = {
        p: value(production_vars[p]) 
        for p in PRODUCTS
    }
    
    df_plan = pd.DataFrame(
        [
            [p, optimal_plan[p], PROFIT_PER_UNIT[p], optimal_plan[p] * PROFIT_PER_UNIT[p]]
            for p in PRODUCTS
        ],
        columns=['Ապրանք', 'Օպտիմալ_Քանակ', 'Միավոր_Շահույթ', 'Ընդհանուր_Շահույթ']
    )
    
    print("\n--------------------------------------------------")
    print("ԱՐԴՅՈՒՆՔ 1: ՕՊՏԻՄԱԼ ԱՐՏԱԴՐԱԿԱՆ ՊԼԱՆ")
    print(df_plan.to_string(index=False, float_format="%.2f"))
    print(f"\nԱռավելագույն Շահույթ: {value(prob.objective):,.2f} $")
    print("--------------------------------------------------")
    
    # ---------------- 2. ԶԳԱՅՈՒՆՈՒԹՅԱՆ ՎԵՐԼՈՒԾՈՒԹՅՈՒՆ (SHADOW PRICES) ----------------
    
    analysis_data = []
    
    for name, constraint in prob.constraints.items():
        if name.endswith("_Սահմանափակում"):
            resource_name = name.replace("_Սահմանափակում", "")
            
            # Ստվերային Գին (Dual Price) - constraint.pi
            shadow_price = constraint.pi if constraint.pi is not None else 0.0
            
            # Չօգտագործված ռեսուրս (Slack) - constraint.slack
            slack = constraint.slack if constraint.slack is not None else 0.0
            
            analysis_data.append({
                'Ռեսուրս': resource_name,
                'Սահմանված_Քանակ': RESOURCE_LIMITS.get(resource_name, 'N/A'),
                'Չօգտագործված_Մնացորդ (Slack)': f"{slack:.2f}",
                'Ստվերային_Գին ($)': f"{shadow_price:.4f}"
            })

    df_analysis = pd.DataFrame(analysis_data)
    
    print("\nԱՐԴՅՈՒՆՔ 2: ՌԵՍՈՒՐՍՆԵՐԻ ԶԳԱՅՈՒՆՈՒԹՅՈՒՆ (SHADOW PRICES):")
    print(df_analysis.to_string(index=False))
    
    # Տնտեսական Մեկնաբանություն
    if not df_analysis.empty:
        df_analysis['Գին'] = df_analysis['Ստվերային_Գին ($)'].str.replace('$', '', regex=False).astype(float)
        critical_row = df_analysis.loc[df_analysis['Գին'].idxmax()]
        
        if critical_row['Գին'] > 1e-4:
            print("\n--- ՌԱԶՄԱՎԱՐԱԿԱՆ ԵԶՐԱԿԱՑՈՒԹՅՈՒՆ ---")
            print(f"Ամենակրիտիկական ռեսուրսը համարվում է **{critical_row['Ռեսուրս']}**-ը։")
            print(f"Այս ռեսուրսի յուրաքանչյուր լրացուցիչ միավորը կավելացնի ընկերության շահույթը ${critical_row['Գին']:,.4f}-ով։")


# ====================================================================
# [2] ԳՈՐԾԱՐԿՄԱՆ ԼՈԳԻԿԱ (ՄՈԴՈՒԼՆԵՐԻ ԱՇԽԱՏԱՆՔԸ)
# ====================================================================

if __name__ == "__main__":
    
    # 1. ՄՈԴՈՒԼ 1: LP ԼՈՒԾՈՒՄ (Գծային Ծրագրավորում)
    print("=====================================================")
    print("ՄՈԴՈՒԼ 1: LP ԼՈՒԾՈՒՄ (ԿՈՏՈՐԱԿԱՅԻՆ ԹՈՒՅԼԱՏՐՎՈՂ)")
    lp_prob, lp_vars = create_and_solve_model(is_integer=False)
    generate_report(lp_prob, lp_vars)
    
    # 2. ՄՈԴՈՒԼ 2: ILP ԼՈՒԾՈՒՄ (Ամբողջաթիվ Ծրագրավորում)
    print("\n=====================================================")
    print("ՄՈԴՈՒԼ 2: ILP ԼՈՒԾՈՒՄ (ԱՄԲՈՂՋ ԹՎԵՐ + ՄԻՆ. ՊԱՀԱՆՋ)")
    ilp_prob, ilp_vars = create_and_solve_model(is_integer=True, required_min_c=30)
    generate_report(ilp_prob, ilp_vars)
    
    # 3. ՄՈԴՈՒԼ 3: ՀԱՄԵՄԱՏՈՒԹՅՈՒՆ
    print("\n=====================================================")
    print("ՄՈԴՈՒԼ 3: LP և ILP ՇԱՀՈՒՅԹՆԵՐԻ ՀԱՄԵՄԱՏՈՒԹՅՈՒՆ")
    
    lp_profit = value(lp_prob.objective)
    ilp_profit = value(ilp_prob.objective)
    profit_difference = lp_profit - ilp_profit
    
    print(f"LP Առավելագույն Շահույթ: {lp_profit:,.2f} $")
    print(f"ILP Առավելագույն Շահույթ: {ilp_profit:,.2f} $")
    print(f"Շահույթի Կորուստը Ամբողջականության Պատճառով: {profit_difference:,.2f} $")
