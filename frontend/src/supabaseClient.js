import { createClient } from '@supabase/supabase-js';

const supabaseUrl = 'https://pidbvnfldduwtzfmdusn.supabase.co';
const supabaseAnonKey = 'sb_publishable_8nTAnvTb5Qt-YHy01eNRRQ_2-vb9VNb';

export const supabase = createClient(supabaseUrl, supabaseAnonKey);
