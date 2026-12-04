using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;

namespace Tanekotoba {
    public sealed class Pair {
        public readonly string Question, Answer;
        public Pair(string q, string a) { Question = q; Answer = a; }
        public static List<Pair> Read(string path) {
            var data = new List<Pair>();
            int line = 0;
            foreach (string row in File.ReadLines(path, new UTF8Encoding(false, true))) {
                line++;
                if (String.IsNullOrWhiteSpace(row)) continue;
                string[] cells = row.Split('\t');
                if (cells.Length != 2 || String.IsNullOrWhiteSpace(cells[0]) || String.IsNullOrWhiteSpace(cells[1]))
                    throw new InvalidDataException(line + "行目は「質問［タブ］答え」の形にしてください。");
                data.Add(new Pair(cells[0].Trim(), cells[1].Trim()));
            }
            if (data.Count == 0) throw new InvalidDataException("会話例がありません。");
            return data;
        }
    }

    // Conditional neural language model. Its parameters start as seeded random numbers.
    public sealed class Model {
        const int Width = 48, Buckets = 4096, History = 4;
        const int End = 0, Start = 1;
        readonly Random init = new Random(3021);
        readonly List<string> tokens = new List<string>();
        readonly Dictionary<string,int> tokenIds = new Dictionary<string,int>(StringComparer.Ordinal);
        readonly List<float[]> question = new List<float[]>(), branches = new List<float[]>();
        readonly List<float[]> context = new List<float[]>();
        int[][] paths;
        public int Epochs { get; private set; }
        public int Vocabulary { get { return tokens.Count; } }
        public int Parameters { get { return Width * (question.Count + context.Count + tokens.Count - 1); } }
        float[] Vector() {
            var w = new float[Width];
            for (int i=0; i<Width; i++) w[i] = (float)((init.NextDouble() - .5) * .18);
            return w;
        }
        void Add(string s) {
            if (tokenIds.ContainsKey(s)) return;
            tokenIds.Add(s, tokens.Count); tokens.Add(s);
            for (int k=0; k<History; k++) context.Add(Vector());
        }
        public Model() {
            for (int i=0; i<Buckets; i++) question.Add(Vector());
            Add("<end>"); Add("<start>"); BuildPaths();
        }
        void BuildPaths() {
            // Low bits first. Extending the vocabulary preserves the old branch decisions.
            paths = new int[tokens.Count][];
            int high = 1;
            for (int id=0; id<tokens.Count; id++) {
                int node=1, prefix=0, span=1;
                var path = new List<int>();
                while (prefix + span < tokens.Count) {
                    bool right = (id & span) != 0;
                    path.Add(right ? node : -node); high=Math.Max(high,node);
                    node = node*2 + (right ? 1 : 0);
                    if (right) prefix += span;
                    span *= 2;
                }
                paths[id]=path.ToArray();
            }
            while (branches.Count <= high) branches.Add(Vector());
        }
        static string Clean(string q) {
            return q.Normalize(NormalizationForm.FormKC).ToLowerInvariant().Trim();
        }
        // A learned copy symbol can reproduce one quoted name, even with unseen characters.
        const string Copy = "\uE000";
        static string Quoted(string q) {
            int start=q.IndexOf('「');
            if(start<0) return "";
            int end=q.IndexOf('」',start+1);
            return end>start+1 ? q.Substring(start,end-start+1) : "";
        }
        static int[] Features(string input) {
            string name=Quoted(input);
            if(name.Length>0) input=input.Replace(name,Copy);
            string s = "^" + Clean(input) + "$";
            var ids = new HashSet<int>();
            for (int i=0; i<s.Length; i++) {
                uint hash=2166136261;
                for (int n=0; n<3 && i+n<s.Length; n++) {
                    hash=unchecked((hash ^ s[i+n])*16777619u);
                    ids.Add((int)((hash ^ (hash>>16)) & (Buckets-1)));
                }
            }
            var result = new int[ids.Count]; ids.CopyTo(result); return result;
        }
        sealed class Example { public int[] Q, A; }
        Example[] Prepare(List<Pair> pairs, bool extend) {
            var arr = new Example[pairs.Count];
            for (int i=0; i<arr.Length; i++) {
                var ans=new List<int>();
                string label=Quoted(pairs[i].Question);
                string target=label.Length>0 ? pairs[i].Answer.Replace(label,Copy) : pairs[i].Answer;
                var elements=StringInfo.GetTextElementEnumerator(target);
                while (elements.MoveNext()) {
                    string symbol=elements.GetTextElement();
                    if (extend) Add(symbol);
                    int id; ans.Add(tokenIds.TryGetValue(symbol,out id) ? id : -1);
                }
                ans.Add(End); arr[i]=new Example { Q=Features(pairs[i].Question), A=ans.ToArray() };
            }
            if (extend) BuildPaths();
            return arr;
        }
        float[] Encode(int[] features) {
            var q=new float[Width];
            float scale=(float)(1/Math.Sqrt(features.Length));
            foreach (int id in features) {
                float[] row=question[id];
                for (int j=0;j<Width;j++) q[j]+=row[j]*scale;
            }
            return q;
        }
        void Hidden(float[] q, int[] hist, float[] h) {
            Array.Copy(q,h,Width);
            for (int k=0;k<History;k++) {
                float[] row=context[hist[k]*History+k];
                for (int j=0;j<Width;j++) h[j]+=row[j];
            }
            for(int j=0;j<Width;j++) h[j]=(float)Math.Tanh(h[j]);
        }
        static void Push(int[] hist,int id) {
            for(int k=History-1;k>0;k--) hist[k]=hist[k-1];
            hist[0]=id;
        }
        static float Prob(float[] row,float[] h) {
            float dot=0;
            for(int j=0;j<Width;j++) dot+=row[j]*h[j];
            return (float)(1/(1+Math.Exp(-dot)));
        }
        static int[] Begin() { return new int[] {Start,Start,Start,Start}; }
        double Fit(Example x, float rate) {
            var q=Encode(x.Q); var h=new float[Width]; var grad=new float[Width];
            var dq=new float[Width]; var hist=Begin(); double loss=0;
            foreach (int id in x.A) {
                Hidden(q,hist,h);
                Array.Clear(grad,0,Width);
                foreach(int step in paths[id]) {
                    float[] row=branches[Math.Abs(step)]; float p=Prob(row,h);
                    loss-=Math.Log(Math.Max(1e-9,step>0 ? p : 1-p));
                    float d=(step>0 ? 1 : 0)-p;
                    for(int j=0;j<Width;j++) {
                        grad[j]+=row[j]*d; row[j]+=rate*d*h[j];
                    }
                }
                for(int j=0;j<Width;j++) { grad[j]*=rate*(1-h[j]*h[j]); dq[j]+=grad[j]; }
                for(int k=0;k<History;k++) {
                    float[] row=context[hist[k]*History+k];
                    for(int j=0;j<Width;j++) row[j]+=grad[j];
                }
                Push(hist,id);
            }
            float scale=(float)(1/Math.Sqrt(x.Q.Length));
            foreach(int index in x.Q) {
                float[] row=question[index];
                for(int j=0;j<Width;j++) row[j]+=scale*Math.Max(-.8f,Math.Min(.8f,dq[j]));
            }
            return loss;
        }
        public void Train(List<Pair> pairs,int count,Action<int,double> report,Func<bool> stop) {
            var examples=Prepare(pairs,true);
            for(int epoch=0;epoch<count && !stop();epoch++) {
                var rng=new Random(unchecked(1009+Epochs*971));
                var order=new int[examples.Length];
                for(int i=0;i<order.Length;i++) order[i]=i;
                double loss=0; long symbols=0;
                float rate=(float)(.045/Math.Sqrt(1+.015*Epochs));
                rate=Math.Max(.007f,rate);
                for(int i=order.Length-1;i>=0;i--) {
                    int other=rng.Next(i+1); int ix=order[other]; order[other]=order[i];
                    Example x=examples[ix]; loss+=Fit(x,rate); symbols+=x.A.Length;
                }
                Epochs++; report(Epochs,loss/symbols);
            }
        }
        sealed class Beam {
            public int[] Hist; public string Text; public double Log; public int Length; public bool Done;
            public double Rank { get { return Log / Math.Pow((5+Length)/6.0,.85); } }
        }
        static void Keep(List<Beam> list,Beam b,int n) {
            int pos=list.Count;
            while(pos>0 && list[pos-1].Rank<b.Rank) pos--;
            if(pos>=n) return;
            list.Insert(pos,b); if(list.Count>n) list.RemoveAt(n);
        }
        public string Reply(string input) {
            const int size=4;
            string label=Quoted(input);
            var q=Encode(Features(input)); var h=new float[Width];
            var beam=new List<Beam> { new Beam { Hist=Begin(), Text="" } };
            var logR=new double[branches.Count]; var logL=new double[branches.Count];
            for(int t=0;t<100;t++) {
                var next=new List<Beam>(); bool active=false;
                foreach(Beam b in beam) {
                    if(b.Done) { Keep(next,b,size); continue; }
                    active=true; Hidden(q,b.Hist,h);
                    for(int j=1;j<branches.Count;j++) {
                        float p=Prob(branches[j],h);
                        logR[j]=Math.Log(Math.Max(1e-12,p)); logL[j]=Math.Log(Math.Max(1e-12,1-p));
                    }
                    for(int id=0;id<tokens.Count;id++) {
                        if(id==Start || (id==End && t==0)) continue;
                        if(tokens[id]==Copy && label.Length==0) continue;
                        double log=b.Log;
                        foreach(int step in paths[id]) log+=step>0?logR[step]:logL[-step];
                        var cand=new Beam { Log=log, Length=b.Length+1, Done=id==End };
                        if(next.Count==size && cand.Rank<=next[size-1].Rank) continue;
                        cand.Hist=(int[])b.Hist.Clone(); Push(cand.Hist,id);
                        cand.Text=id==End?b.Text:b.Text+tokens[id]; Keep(next,cand,size);
                    }
                }
                beam=next; if(!active) break;
            }
            return beam[0].Text.Replace(Copy,label);
        }
        static void WriteRows(BinaryWriter writer,List<float[]> rows) {
            foreach(float[] row in rows) foreach(float x in row) writer.Write(x);
        }
        static void ReadRows(BinaryReader reader,List<float[]> rows) {
            foreach(float[] row in rows) for(int j=0;j<Width;j++) row[j]=reader.ReadSingle();
        }
        public void Save(string path) {
            string temp=path+"."+Guid.NewGuid().ToString("N")+".tmp";
            try {
                using(var fs=File.Create(temp)) using(var w=new BinaryWriter(fs,Encoding.UTF8)) {
                    w.Write("TANE-LM-1"); w.Write(Epochs); w.Write(tokens.Count);
                    for(int i=2;i<tokens.Count;i++) w.Write(tokens[i]);
                    WriteRows(w,question); WriteRows(w,context); WriteRows(w,branches);
                    w.Flush(); fs.Flush(true);
                }
                if(File.Exists(path)) File.Replace(temp,path,null); else File.Move(temp,path);
            } finally { if(File.Exists(temp)) File.Delete(temp); }
        }
        public static Model Load(string path) {
            var m=new Model();
            using(var r=new BinaryReader(File.OpenRead(path),Encoding.UTF8)) {
                if(r.ReadString()!="TANE-LM-1") throw new InvalidDataException("モデル形式が違います。");
                m.Epochs=r.ReadInt32(); int n=r.ReadInt32();
                if(n<2||n>100000||m.Epochs<0) throw new InvalidDataException("モデルの見出しが壊れています。");
                for(int i=2;i<n;i++) m.Add(r.ReadString());
                m.BuildPaths(); ReadRows(r,m.question); ReadRows(r,m.context); ReadRows(r,m.branches);
                if(r.BaseStream.Position!=r.BaseStream.Length) throw new InvalidDataException("モデルの長さが一致しません。");
            }
            return m;
        }
    }
}
